from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_kai_semantic_decisions as kai


class KaiDecisionRunnerTests(unittest.TestCase):
    def test_current_user_view_uses_last_user_message_only(self):
        case = {
            "messages": [
                {"role": "system", "content": "system prompt"},
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": "answer"},
                {"role": "user", "content": "当前问题"},
            ],
            "tools": [{"type": "function", "function": {"name": "lookup"}}],
        }
        self.assertEqual(kai.state_for_case(case, "current-user"), "当前问题")

    def test_request_json_view_preserves_messages_and_tools(self):
        case = {
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [{"type": "function", "function": {"name": "lookup"}}],
        }
        state = kai.state_for_case(case, "request-json")
        self.assertEqual(state["messages"], case["messages"])
        self.assertEqual(state["tools"], case["tools"])

    def test_complexity_question_has_three_ordered_classes(self):
        question = kai.complexity_question()
        self.assertEqual(question["type"], "choice")
        self.assertEqual(list(question["criteria"]), ["easy", "medium", "hard"])

    def test_upstream_canonical_question_matches_v05_preset(self):
        question = kai.complexity_question("upstream-canonical")
        self.assertEqual(question["instructions"], "How difficult is this request to answer well?")
        self.assertEqual(question["criteria"], {
            "easy": "straightforward retrieval, rewriting or formatting",
            "medium": "several steps of reasoning or a moderate amount of code or analysis",
            "hard": "advanced multi-step reasoning or specialized expertise",
        })

    def test_parse_answer_maps_model_output(self):
        record = kai.parse_answer(
            "case-1",
            {
                "type": "choice",
                "choice": "hard",
                "probabilities": {"easy": 0.1, "medium": 0.2, "hard": 0.7},
                "confidence": 0.8,
            },
            latency_ms=12.5,
            input_tokens=42,
        )
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["difficulty"], "hard")
        self.assertEqual(record["confidence"], 0.8)
        self.assertEqual(record["probabilities"]["hard"], 0.7)
        self.assertEqual(record["latency_ms"], 12.5)
        self.assertEqual(record["input_tokens"], 42)
        self.assertEqual(record["execution_kind"], "real_model_inference")

    def test_parse_answer_preserves_unavailable_error(self):
        record = kai.parse_answer("case-1", {"error": "max_length_exceeded"}, latency_ms=1.0, input_tokens=0)
        self.assertEqual(record["status"], "unavailable")
        self.assertIsNone(record["difficulty"])
        self.assertIsNone(record["confidence"])
        self.assertEqual(record["error"], "max_length_exceeded")

    def test_systemone_body_requests_meta_and_uses_selected_view(self):
        case = {"messages": [{"role": "user", "content": "hello"}], "tools": []}
        body = kai.systemone_body(case, "current-user")
        self.assertEqual(body["state"], "hello")
        self.assertEqual(body["questions"]["complexity"]["type"], "choice")
        self.assertIs(body["options"]["return_meta"], True)

    def test_parse_server_timing_extracts_milliseconds(self):
        timing = kai.parse_server_timing("parse;dur=0.281, tokenize;dur=2.432, forward;dur=605.282, total;dur=609.207")
        self.assertAlmostEqual(timing["forward_ms"], 605.282)
        self.assertAlmostEqual(timing["total_ms"], 609.207)

    def test_http_inference_record_keeps_runtime_meta_and_timing(self):
        response = {
            "model": "Decision-2.0-Kai-0.6B",
            "answers": {"complexity": {
                "type": "choice", "choice": "easy",
                "probabilities": {"easy": 0.7, "medium": 0.2, "hard": 0.1},
                "confidence": 0.55,
            }},
            "usage": {"input_tokens": 42, "output_tokens": 0},
            "meta": {"model_sha256": "abc", "compute_ms": 12.3, "queue_ms": 0.4},
        }
        with patch.object(kai, "post_systemone", return_value=(200, response, {"server-timing": "forward;dur=12.3, total;dur=13.0"})):
            record = kai.infer_one_http("case-1", {"messages": [{"role": "user", "content": "hello"}], "tools": []}, "http://127.0.0.1:18100", "current-user")
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["difficulty"], "easy")
        self.assertEqual(record["model_sha256"], "abc")
        self.assertAlmostEqual(record["server_forward_ms"], 12.3)
        self.assertAlmostEqual(record["latency_ms"], 13.0)
        self.assertEqual(record["confidence_definition"], "choice_margin_normalized")

    def test_windows_fingerprint_preserves_real_file_digests(self):
        identity = {"files_sha256": {r"backbone\model.bin": "abc"}}
        expected = kai.canonical_hash({"backbone/model.bin": "abc"})
        with patch.object(kai, "EXPECTED_MODEL_SHA256", expected):
            self.assertEqual(kai.portable_kai_fingerprint(identity)["model_sha256"], expected)
            with self.assertRaisesRegex(ValueError, "pinned model"):
                kai.portable_kai_fingerprint({"files_sha256": {r"backbone\model.bin": "changed"}})
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                kai.portable_kai_fingerprint({"files_sha256": {r"a\b": "x", "a/b": "x"}})

    def test_project_view_precedes_hub_in_normal_and_offline_runs(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(kai, "ROOT", Path(tmp)):
            view = kai.kai_view_path(kai.MODEL_REVISION)
            view.mkdir(parents=True)
            marker = view.with_name(view.name + ".source.json")
            marker.write_text(json.dumps({"revision": kai.MODEL_REVISION}), encoding="utf-8")
            weights = view / "weights"
            weights.write_bytes(b"test")
            manifest = view / "MODEL_MANIFEST.json"
            manifest.write_text(json.dumps({"files_sha256": {"weights": kai.sha256_file(weights)}}), encoding="utf-8")
            with patch.object(kai, "EXPECTED_MANIFEST_SHA256", kai.sha256_file(manifest)):
                for offline in (False, True):
                    path = kai.resolve_model_path(None, kai.MODEL_ID, kai.MODEL_REVISION, offline)
                    self.assertEqual(path, view.resolve())
                weights.write_bytes(b"bad")
                with self.assertRaisesRegex(ValueError, "corrupt Kai file"):
                    kai.resolve_model_path(None, kai.MODEL_ID, kai.MODEL_REVISION, True)
                manifest.write_text("{}", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "manifest"):
                    kai.verified_kai_view()
                marker.write_text('{"revision":"other"}', encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "revision"):
                    kai.verified_kai_view()

    def test_explicit_model_and_other_revisions_do_not_use_pinned_view(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        with tempfile.TemporaryDirectory() as tmp, patch.object(kai, "ROOT", Path(tmp)):
            folder = Path(tmp)
            download = Mock(return_value=tmp)
            hub = SimpleNamespace(snapshot_download=download)
            with patch.dict("sys.modules", {"huggingface_hub": hub}):
                self.assertEqual(kai.resolve_model_path(folder, kai.MODEL_ID, kai.MODEL_REVISION, True), folder.resolve())
                download.assert_not_called()
                kai.resolve_model_path(None, kai.MODEL_ID, kai.MODEL_REVISION, False)
                download.assert_called_once_with(kai.MODEL_ID, revision=kai.MODEL_REVISION, local_files_only=False)
                with patch.object(kai, "verified_kai_view", side_effect=AssertionError("wrong model")):
                    for repo, rev in (("other/model", kai.MODEL_REVISION), (kai.MODEL_ID, "other")):
                        kai.resolve_model_path(None, repo, rev, True)
                        download.assert_called_with(repo, revision=rev, local_files_only=True)

    def test_dry_run_does_not_import_or_load_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dataset = folder / "cases.json"
            dataset.write_text(json.dumps({
                "schema_version": 1,
                "dataset_version": "test-v1",
                "source": "synthetic",
                "seed": 1,
                "cases": [{
                    "id": "case-1",
                    "split": "development",
                    "messages": [{"role": "user", "content": "hello"}],
                    "tools": [],
                }],
            }), encoding="utf-8")
            output = io.StringIO()
            with patch.object(kai, "load_model", side_effect=AssertionError("model must not load")):
                with contextlib.redirect_stdout(output):
                    code = kai.main([
                        "--dataset", str(dataset),
                        "--output-dir", str(folder / "out"),
                        "--split", "development",
                        "--dry-run",
                    ])
            self.assertEqual(code, 0)
            plan = json.loads(output.getvalue())
            self.assertEqual(plan["status"], "dry_run")
            self.assertEqual(plan["requests"][0]["id"], "case-1")
            self.assertFalse((folder / "out").exists())


if __name__ == "__main__":
    unittest.main()
