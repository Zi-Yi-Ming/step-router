from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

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

    def test_http_inference_preserves_observed_identity_fields(self):
        response = {
            "model": "runtime-model",
            "answers": {"complexity": {
                "type": "choice", "choice": "easy",
                "probabilities": {"easy": 0.7, "medium": 0.2, "hard": 0.1},
            }},
            "usage": {"input_tokens": 42},
            "meta": {
                "model_id": "runtime-model", "revision": "runtime-revision",
                "model_sha256": "runtime-sha", "manifest_sha256": "runtime-manifest",
            },
        }
        with patch.object(kai, "post_systemone", return_value=(200, response, {})):
            record = kai.infer_one_http(
                "case-1", {"messages": [{"role": "user", "content": "hello"}], "tools": []},
                "http://mock.invalid", "current-user",
            )
        self.assertEqual(record["model_id"], "runtime-model")
        self.assertEqual(record["revision"], "runtime-revision")
        self.assertEqual(record["model_sha256"], "runtime-sha")
        self.assertEqual(record["manifest_sha256"], "runtime-manifest")

    def infer_http_identity(self, *, model=None, meta=None):
        response = {
            "answers": {"complexity": {
                "type": "choice", "choice": "easy",
                "probabilities": {"easy": 0.7, "medium": 0.2, "hard": 0.1},
                "confidence": 0.55,
            }},
            "usage": {"input_tokens": 42, "output_tokens": 0},
            "meta": meta or {},
        }
        if model is not None:
            response["model"] = model
        with patch.object(kai, "post_systemone", return_value=(200, response, {})):
            return kai.infer_one_http(
                "case-1", {"messages": [{"role": "user", "content": "hello"}], "tools": []},
                "http://mock.invalid", "current-user",
            )

    def test_http_payload_and_meta_model_conflict_preserves_evidence_and_expected_observed(self):
        expected = {"model_id": kai.MODEL_ID}
        for payload_model, meta_model in (
            ("other/model", kai.MODEL_ID),
            (kai.MODEL_ID, "other/model"),
        ):
            with self.subTest(payload_model=payload_model, meta_model=meta_model):
                record = self.infer_http_identity(model=payload_model, meta={"model_id": meta_model})
                self.assertEqual(record["status"], "identity_mismatch")
                self.assertIsNone(record["difficulty"])
                self.assertIsNone(record["confidence"])
                self.assertIsNone(record["probabilities"])
                sources = {"payload": payload_model, "meta": meta_model}
                self.assertEqual(record["model_id_sources"], sources)
                validation = kai.validate_identity(record, expected)
                self.assertEqual(validation["status"], "conflict")
                self.assertEqual(validation["missing_fields"], [])
                self.assertEqual(validation["conflicts"]["model_id"], {
                    "expected": kai.MODEL_ID,
                    "observed": meta_model,
                    "sources": sources,
                })
                self.assertEqual(record["expected_model_identity"], expected)
                self.assertEqual(record["observed_model_identity"], {"model_id": meta_model})

    def test_http_payload_only_model_identity_is_legitimate(self):
        meta = {
            "revision": kai.MODEL_REVISION,
            "model_sha256": kai.EXPECTED_MODEL_SHA256,
            "manifest_sha256": kai.EXPECTED_MANIFEST_SHA256,
        }
        record = self.infer_http_identity(model=kai.MODEL_ID, meta=meta)
        expected = {"model_id": kai.MODEL_ID, **meta}
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["model_id"], kai.MODEL_ID)
        self.assertEqual(kai.validate_identity(record, expected)["status"], "matched")

    def test_http_meta_only_short_model_identity_is_legitimate(self):
        meta = {
            "model_id": "Decision-2.0-Kai-0.6B",
            "revision": kai.MODEL_REVISION,
            "model_sha256": kai.EXPECTED_MODEL_SHA256,
            "manifest_sha256": kai.EXPECTED_MANIFEST_SHA256,
        }
        record = self.infer_http_identity(meta=meta)
        expected = {"model_id": kai.MODEL_ID, **{key: value for key, value in meta.items() if key != "model_id"}}
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["model_id"], "Decision-2.0-Kai-0.6B")
        self.assertEqual(kai.validate_identity(record, expected)["status"], "matched")

    def test_http_full_and_short_model_ids_are_compatible_in_either_source(self):
        for payload_model, meta_model in (
            (kai.MODEL_ID, "Decision-2.0-Kai-0.6B"),
            ("Decision-2.0-Kai-0.6B", kai.MODEL_ID),
        ):
            with self.subTest(payload_model=payload_model, meta_model=meta_model):
                record = self.infer_http_identity(model=payload_model, meta={"model_id": meta_model})
                self.assertEqual(record["status"], "ok")
                self.assertEqual(kai.validate_identity(record, {"model_id": kai.MODEL_ID})["status"], "matched")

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


class KaiDecisionRunRegressionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.dataset = self.folder / "cases.json"
        self.dataset.write_text("{}", encoding="utf-8")
        self.cases = [
            {"id": "case-1", "messages": [{"role": "user", "content": "hello"}], "tools": []},
            {"id": "case-2", "messages": [{"role": "user", "content": "world"}], "tools": []},
        ]

    def args(self, runtime, *, repeats=1, warmup=0, repo_id=kai.MODEL_ID, revision=kai.MODEL_REVISION):
        return SimpleNamespace(
            runtime=runtime,
            dataset=self.dataset,
            split="all",
            output_dir=self.folder / f"{runtime}-{len(list(self.folder.iterdir()))}",
            base_url="http://mock.invalid",
            runtime_container=None,
            model_path=self.folder,
            repo_id=repo_id,
            revision=revision,
            local_files_only=True,
            device="cpu",
            threads=2,
            input_view="current-user",
            question_profile="upstream-canonical",
            warmup=warmup,
            performance_repeats=repeats,
            seed=1,
            model_load_ms=1.0,
        )

    def record(self, case_id, status="ok", latency=10.0, **identity):
        answer = {"choice": "easy", "probabilities": {"easy": 0.8, "medium": 0.1, "hard": 0.1}}
        if status != "ok":
            answer = {"error": status}
        record = kai.parse_answer(case_id, answer, latency_ms=latency, input_tokens=1)
        record["status"] = status
        record.update({
            "model_id": identity.get("model_id", kai.MODEL_ID),
            "revision": identity.get("revision", kai.MODEL_REVISION),
            "model_sha256": identity.get("model_sha256", kai.EXPECTED_MODEL_SHA256),
            "runtime_meta": identity,
        })
        record.update(identity)
        return record

    def mock_environment(self, stack, *, manifest=None):
        stack.enter_context(patch.object(kai, "load_cases", return_value=self.cases[:1]))
        stack.enter_context(patch.object(kai, "resolve_model_path", return_value=self.folder))
        model = SimpleNamespace(
            manifest=manifest or {"identity": {"model_sha256": kai.EXPECTED_MODEL_SHA256}},
            system_one=Mock(return_value={"answers": {"complexity": {
                "choice": "easy", "probabilities": {"easy": 0.8, "medium": 0.1, "hard": 0.1},
            }}}),
        )
        stack.enter_context(patch.object(kai, "load_model", return_value=(model, 1.0)))
        stack.enter_context(patch.object(kai, "hardware_metadata", return_value={}))
        stack.enter_context(patch.object(kai, "process_metrics", return_value={}))
        stack.enter_context(patch.object(kai, "peak_working_set_bytes", return_value=None))
        stack.enter_context(patch.object(kai, "gpu_metrics", return_value={"used": False}))
        stack.enter_context(patch.object(kai, "runtime_versions", return_value={}))
        stack.enter_context(patch.object(kai, "git_sha", return_value="test-git"))
        return model

    def run_direct(self, records, **options):
        with ExitStack() as stack:
            self.mock_environment(stack, manifest=options.pop("manifest", None))
            stack.enter_context(patch.object(kai, "infer_one", side_effect=[(record, {}) for record in records]))
            return kai.run_direct(self.args("direct", **options), "test-run")

    def run_srun(self, records, *, card=None, **options):
        with ExitStack() as stack:
            self.mock_environment(stack)
            card = card or {
                "id": "Decision-2.0-Kai-0.6B", "ready": True,
                "model_sha256": kai.EXPECTED_MODEL_SHA256,
            }
            stack.enter_context(patch.object(kai, "get_json", return_value={"data": [card]}))
            stack.enter_context(patch.object(kai, "docker_stats", return_value=None))
            stack.enter_context(patch.object(kai, "container_peak_memory", return_value=None))
            pending = iter(records)

            def infer(case_id, *_args, **_kwargs):
                if case_id.startswith("warmup-"):
                    return self.record(case_id)
                return next(pending)

            stack.enter_context(patch.object(kai, "infer_one_http", side_effect=infer))
            return kai.run_srun(self.args("srun", **options), "test-run")


    def test_all_successful_repeats_for_one_case_are_completed_in_both_runtimes(self):
        for runner in (self.run_direct, self.run_srun):
            with self.subTest(runtime=runner.__name__):
                metadata = runner([self.record("case-1")] * 3, repeats=3)
                self.assertEqual(metadata["status"], "completed")
                self.assertEqual(metadata["total_cases"], 1)
                self.assertEqual(metadata["successful_cases"], 1)
                self.assertEqual(metadata["total_attempts"], 3)
                self.assertEqual(metadata["successful_attempts"], 3)
                self.assertEqual(metadata["failed_attempts"], 0)
                self.assertEqual(metadata["expected_technical_attempts"], 3)

    def test_direct_timeouts_are_not_completed_even_when_first_repeat_succeeds(self):
        metadata = self.run_direct([
            self.record("case-1"), self.record("case-1", "timeout"), self.record("case-1", "timeout"),
        ], repeats=3)
        self.assertEqual(metadata["status"], "completed_with_failures")
        self.assertEqual(metadata["successful_cases"], 1)
        self.assertEqual(metadata["successful_attempts"], 1)
        self.assertEqual(metadata["failed_attempts"], 2)

    def test_srun_timeout_is_not_hidden_by_a_successful_first_repeat(self):
        metadata = self.run_srun([
            self.record("case-1"), self.record("case-1", "timeout"),
        ], repeats=2)
        self.assertEqual(metadata["status"], "completed_with_failures")
        self.assertEqual(metadata["total_cases"], 1)
        self.assertEqual(metadata["successful_cases"], 1)
        self.assertEqual(metadata["total_attempts"], 2)
        self.assertEqual(metadata["successful_attempts"], 1)
        self.assertEqual(metadata["failed_attempts"], 1)
        self.assertEqual(metadata["expected_technical_attempts"], 2)

    def test_later_success_never_replaces_a_failed_first_repeat(self):
        for runner in (self.run_direct, self.run_srun):
            with self.subTest(runner=runner.__name__):
                metadata = runner([
                    self.record("case-1", "timeout"), self.record("case-1"),
                ], repeats=2)
                decisions = [json.loads(line) for line in self._latest_decisions_path(runner.__name__).read_text(encoding="utf-8").splitlines()]
                self.assertEqual(decisions[0]["status"], "timeout")
                self.assertEqual(decisions[0]["repeat_index"], 0)

    def _latest_decisions_path(self, runtime):
        runtime = runtime.removeprefix("run_")
        outputs = sorted(self.folder.glob(f"{runtime}-*"), key=lambda path: path.stat().st_mtime_ns)
        return outputs[-1] / "decisions.jsonl"

    def test_success_latency_excludes_failed_attempts(self):
        for runner in (self.run_direct, self.run_srun):
            with self.subTest(runner=runner.__name__):
                metadata = runner([
                    self.record("case-1", latency=10.0),
                    self.record("case-1", "timeout", latency=999.0),
                    self.record("case-1", latency=30.0),
                ], repeats=3)
                self.assertEqual(metadata["inference_latency"]["count"], 2)
                self.assertAlmostEqual(metadata["inference_latency"]["mean_ms"], 20.0)
                self.assertEqual(metadata["failure_latency"]["count"], 1)
                self.assertAlmostEqual(metadata["failure_latency"]["mean_ms"], 999.0)

    def test_warmup_records_actual_executed_requests(self):
        for runner in (self.run_direct, self.run_srun):
            with self.subTest(runner=runner.__name__):
                metadata = runner([self.record("case-1")], warmup=2)
                self.assertEqual(metadata["warmup_requests"], 2)
                self.assertEqual(metadata["warmup_latency"]["count"], 2)

    def test_invalid_repeats_and_warmup_are_rejected_before_running(self):
        dataset = self.dataset
        for extra in (
            ["--performance-repeats", "0"],
            ["--performance-repeats", "-1"],
            ["--warmup", "-1"],
            ["--warmup", str(len(kai.WARMUP_STATES) + 1)],
        ):
            with self.subTest(extra=extra), patch.object(kai, "run", return_value={"status": "completed"}) as run, patch.object(kai, "load_cases", return_value=[]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                    kai.main(["--dataset", str(dataset), "--output-dir", str(self.folder / "invalid"), *extra])
                self.assertEqual(raised.exception.code, 2)
                run.assert_not_called()


    def test_srun_rejects_explicit_identity_conflicts_without_rewriting_observations(self):
        conflicts = {
            "model_sha256": "f" * 64,
            "revision": "wrong-revision",
            "model_id": "wrong/model",
            "manifest_sha256": "e" * 64,
        }
        for field, value in conflicts.items():
            with self.subTest(field=field):
                observed = self.record("case-1", **{field: value})
                metadata = self.run_srun([observed])
                decisions = [json.loads(line) for line in self._latest_decisions_path("srun").read_text(encoding="utf-8").splitlines()]
                self.assertEqual(decisions[0]["status"], "identity_mismatch")
                self.assertEqual(decisions[0][field], value)
                self.assertEqual(decisions[0]["runtime_meta"][field], value)
                self.assertEqual(decisions[0]["observed_model_identity"][field], value)
                self.assertEqual(metadata["status"], "completed_with_failures")
                self.assertEqual(metadata["failed_attempts"], 1)
                self.assertEqual(metadata["expected_model_identity"]["model_sha256"], kai.EXPECTED_MODEL_SHA256)
                self.assertEqual(metadata["observed_model_identity"][field], value)
                self.assertEqual(metadata["startup_model_identity"]["model_sha256"], kai.EXPECTED_MODEL_SHA256)

    def test_srun_runtime_meta_conflict_overrides_stale_top_level_identity(self):
        record = self.record("case-1", revision="wrong-runtime-revision")
        record["revision"] = kai.MODEL_REVISION
        metadata = self.run_srun([record])
        decisions = [json.loads(line) for line in self._latest_decisions_path("srun").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(decisions[0]["status"], "identity_mismatch")
        self.assertEqual(decisions[0]["observed_model_identity"]["revision"], "wrong-runtime-revision")
        self.assertEqual(metadata["observed_model_identity"]["revision"], "wrong-runtime-revision")

    def test_srun_same_basename_from_different_repository_is_an_identity_conflict(self):
        record = self.record("case-1", model_id="other/Decision-2.0-Kai-0.6B")
        metadata = self.run_srun([record])
        decisions = [json.loads(line) for line in self._latest_decisions_path("srun").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(decisions[0]["status"], "identity_mismatch")
        self.assertEqual(metadata["status"], "completed_with_failures")

    def test_srun_metadata_preserves_all_observed_identities(self):
        first = self.record("case-1")
        second = self.record("case-1", revision="other-revision")
        metadata = self.run_srun([first, second], repeats=2)
        identities = metadata["observed_model_identities"]
        self.assertEqual(len(identities), 2)
        self.assertEqual(
            {identity["revision"] for identity in identities},
            {kai.MODEL_REVISION, "other-revision"},
        )
        self.assertEqual(metadata["identity_validation"]["status"], "conflict")

    def test_srun_null_runtime_meta_field_is_missing_not_a_match(self):
        record = self.record("case-1")
        record["runtime_meta"] = {"revision": None}
        self.run_srun([record])
        decisions = [json.loads(line) for line in self._latest_decisions_path("srun").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(decisions[0]["status"], "ok")
        self.assertIn("revision", decisions[0]["identity_validation"]["missing_fields"])

    def test_srun_distinguishes_missing_identity_fields_from_conflicts(self):
        record = self.record("case-1")
        record.pop("revision")
        record.pop("model_id")
        record["runtime_meta"] = {}
        metadata = self.run_srun([record])
        decisions = [json.loads(line) for line in self._latest_decisions_path("srun").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(decisions[0]["status"], "ok")
        validation = decisions[0]["identity_validation"]
        self.assertEqual(validation["status"], "missing")
        self.assertEqual(set(validation["missing_fields"]), {"model_id", "revision", "manifest_sha256"})
        self.assertEqual(validation["conflicts"], {})
        self.assertEqual(metadata["identity_validation"]["missing_fields"], ["manifest_sha256", "model_id", "revision"])

    def test_direct_custom_identity_does_not_use_default_kai_constants(self):
        manifest = {"identity": {"model_sha256": "custom-sha"}, "model_name": "custom-model"}
        metadata = self.run_direct(
            [self.record("case-1")], repo_id="custom/model", revision="custom-revision", manifest=manifest,
        )
        decisions = [json.loads(line) for line in self._latest_decisions_path("direct").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(metadata["model_id"], "custom/model")
        self.assertEqual(metadata["model_revision"], "custom-revision")
        self.assertEqual(metadata["model_sha256"], "custom-sha")
        self.assertEqual(metadata["status"], "completed")
        self.assertEqual(metadata["expected_model_identity"]["model_id"], "custom/model")
        self.assertEqual(metadata["expected_model_identity"]["revision"], "custom-revision")
        self.assertEqual(metadata["observed_model_identity"]["model_sha256"], "custom-sha")
        self.assertIsNone(decisions[0]["model_id"])
        self.assertIsNone(decisions[0]["revision"])
        self.assertEqual(decisions[0]["expected_model_identity"]["model_id"], "custom/model")
        self.assertEqual(decisions[0]["expected_model_identity"]["revision"], "custom-revision")
        self.assertEqual(decisions[0]["model_sha256"], "custom-sha")

    def test_direct_observed_identity_is_not_replaced_by_requested_identity(self):
        manifest = {
            "repo_id": "observed/model",
            "revision": "observed-revision",
            "identity": {"model_sha256": "observed-sha"},
        }
        metadata = self.run_direct(
            [self.record("case-1")], repo_id="requested/model", revision="requested-revision", manifest=manifest,
        )
        decisions = [json.loads(line) for line in self._latest_decisions_path("direct").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(decisions[0]["status"], "identity_mismatch")
        self.assertEqual(decisions[0]["model_id"], "observed/model")
        self.assertEqual(decisions[0]["revision"], "observed-revision")
        self.assertEqual(decisions[0]["expected_model_identity"]["model_id"], "requested/model")
        self.assertEqual(metadata["status"], "completed_with_failures")

    def test_direct_pinned_model_hash_conflict_is_not_successful(self):
        metadata = self.run_direct(
            [self.record("case-1")], manifest={"identity": {"model_sha256": "f" * 64}},
        )
        decisions = [json.loads(line) for line in self._latest_decisions_path("direct").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(decisions[0]["status"], "identity_mismatch")
        self.assertEqual(metadata["status"], "completed_with_failures")

    def test_direct_pinned_manifest_hash_conflict_is_not_successful(self):
        for manifest in (
            {
                "repo_id": kai.MODEL_ID,
                "revision": kai.MODEL_REVISION,
                "manifest_sha256": "f" * 64,
                "identity": {"model_sha256": kai.EXPECTED_MODEL_SHA256},
            },
            {
                "repo_id": kai.MODEL_ID,
                "revision": kai.MODEL_REVISION,
                "identity": {
                    "model_sha256": kai.EXPECTED_MODEL_SHA256,
                    "manifest_sha256": "f" * 64,
                },
            },
        ):
            with self.subTest(manifest=manifest):
                metadata = self.run_direct([self.record("case-1")], manifest=manifest)
                decisions = [json.loads(line) for line in self._latest_decisions_path("direct").read_text(encoding="utf-8").splitlines()]
                decision = decisions[0]
                self.assertEqual(decision["status"], "identity_mismatch")
                self.assertEqual(decision["manifest_sha256"], "f" * 64)
                self.assertEqual(decision["expected_model_identity"]["manifest_sha256"], kai.EXPECTED_MANIFEST_SHA256)
                self.assertEqual(decision["observed_model_identity"]["manifest_sha256"], "f" * 64)
                self.assertEqual(decision["identity_validation"]["conflicts"]["manifest_sha256"], {
                    "expected": kai.EXPECTED_MANIFEST_SHA256,
                    "observed": "f" * 64,
                })
                self.assertEqual(metadata["status"], "completed_with_failures")
                self.assertEqual(metadata["failed_attempts"], 1)

    def test_direct_pinned_missing_manifest_hash_remains_missing_not_matched(self):
        manifest = {
            "repo_id": kai.MODEL_ID,
            "revision": kai.MODEL_REVISION,
            "identity": {"model_sha256": kai.EXPECTED_MODEL_SHA256},
        }
        metadata = self.run_direct([self.record("case-1")], manifest=manifest)
        decisions = [json.loads(line) for line in self._latest_decisions_path("direct").read_text(encoding="utf-8").splitlines()]
        decision = decisions[0]
        self.assertEqual(decision["status"], "ok")
        self.assertIsNone(decision["manifest_sha256"])
        self.assertEqual(decision["expected_model_identity"]["manifest_sha256"], kai.EXPECTED_MANIFEST_SHA256)
        self.assertIsNone(decision["observed_model_identity"]["manifest_sha256"])
        self.assertEqual(decision["identity_validation"]["status"], "missing")
        self.assertEqual(decision["identity_validation"]["missing_fields"], ["manifest_sha256"])
        self.assertEqual(decision["identity_validation"]["conflicts"], {})
        self.assertEqual(metadata["identity_validation"]["status"], "missing")
        self.assertEqual(metadata["identity_validation"]["missing_fields"], ["manifest_sha256"])

    def test_served_model_card_still_requires_pinned_hash_ready_and_one_model(self):
        for cards in (
            [],
            [{"id": "kai", "ready": True, "model_sha256": "wrong"}],
            [{"id": "kai", "ready": False, "model_sha256": kai.EXPECTED_MODEL_SHA256}],
            [{"id": "kai", "ready": True, "model_sha256": kai.EXPECTED_MODEL_SHA256}] * 2,
        ):
            with self.subTest(cards=cards), patch.object(kai, "get_json", return_value={"data": cards}):
                with self.assertRaises(ValueError):
                    kai.served_model_card("http://mock.invalid")


if __name__ == "__main__":
    unittest.main()
