from __future__ import annotations

import csv
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from step_router.cache import build_plan, build_public_context, run_experiment, summarize_records


def fake_transport(_url, model, _messages, _api_key, _timeout, **_kwargs):
    return {
        "http_status": 200,
        "response_model": model,
        "request_id": "mock-request",
        "ttft_ms": 10.0,
        "first_reasoning_ms": None,
        "first_delta_ms": 10.0,
        "time_to_headers_ms": 1.0,
        "total_latency_ms": 20.0,
        "finish": "stop",
        "done": True,
        "content": "mock response",
        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
    }


class CacheTests(unittest.TestCase):
    def test_plan_has_16_or_24_requests_and_unique_prefixes(self):
        plan = build_plan(8192, 1, "fixed-run", policies=False)
        self.assertEqual(len(plan), 16)
        self.assertEqual(len({item["prefix_id"] for item in plan}), 4)
        policy_plan = build_plan(8192, 1, "fixed-run", policies=True)
        self.assertEqual(len(policy_plan), 24)
        self.assertEqual([item["group"] for item in policy_plan[-8:]], ["E"] * 4 + ["F"] * 4)

    def test_public_context_is_deterministic(self):
        self.assertEqual(build_public_context(1000, "a"), build_public_context(1000, "a"))
        self.assertTrue(build_public_context(1000, "a").startswith("PUBLIC_CONTEXT_ID=a"))

    def test_weighted_cache_rate_uses_token_sums(self):
        rows = [
            {"ok": True, "identity_status": "verified", "usage": {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 100}}},
            {"ok": True, "identity_status": "verified", "usage": {"prompt_tokens": 300, "prompt_tokens_details": {"cached_tokens": 0}}},
        ]
        summary = summarize_records(rows, planned=2)
        self.assertAlmostEqual(summary["cache_hit_rate"], 0.25)
        self.assertEqual(summary["uncached_tokens"], 300)

    def test_missing_cache_is_unobservable(self):
        summary = summarize_records([{"ok": True, "identity_status": "verified", "usage": {"prompt_tokens": 100}}], planned=1)
        self.assertIsNone(summary["cache_hit_rate"])
        self.assertFalse(summary["cache_observable"])

    def test_dry_run_does_not_call_transport(self):
        def fail(*_args, **_kwargs):
            raise AssertionError("transport called")
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment({}, Path(tmp), dry_run=True, transport=fail)
            self.assertEqual(result["status"], "dry_run")
            self.assertEqual(len(result["plan"]), 16)
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_mock_run_writes_all_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment({}, Path(tmp), mock=True, run_id="mock-run", transport=fake_transport)
            folder = Path(result["folder"])
            rows = [json.loads(line) for line in (folder / "turns.jsonl").read_text(encoding="utf-8").splitlines()]
            with (folder / "summary.csv").open(encoding="utf-8", newline="") as handle:
                summary = list(csv.DictReader(handle))
            self.assertEqual(result["status"], "completed_mock")
            self.assertEqual(len(rows), 16)
            self.assertTrue(all(row["mock"] for row in rows))
            self.assertEqual(rows[-1]["model_switch_count"], 3)
            self.assertTrue((folder / "report.md").exists())
            self.assertTrue((folder / "report.html").exists())
            self.assertTrue(any(row["scope"] == "overall" for row in summary))

    def test_real_run_uses_request_chat_by_default(self):
        def echo(_url, model, _messages, _api_key, _timeout, **_kwargs):
            return {
                "http_status": 200, "response_model": model, "request_id": "real-mock",
                "ttft_ms": 1.0, "total_latency_ms": 2.0, "content": "ok", "finish": "stop", "done": True,
                "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
            }
        with patch("step_router.cache.request_chat", side_effect=echo) as transport:
            with tempfile.TemporaryDirectory() as tmp:
                result = run_experiment({"STEP_PLAN_API_KEY": "secret-key"}, Path(tmp), context_tokens=100, run_id="real-default")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(transport.call_count, 16)

    def test_wrong_response_model_fails_without_counting_switches(self):
        def always_step5(_url, _model, _messages, _api_key, _timeout, **_kwargs):
            return {
                "http_status": 200, "response_model": "step-5", "request_id": "wrong-model",
                "ttft_ms": 1.0, "total_latency_ms": 2.0, "content": "ok", "finish": "stop", "done": True,
                "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
            }
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment({"STEP_PLAN_API_KEY": "secret-key"}, Path(tmp), context_tokens=100, run_id="wrong-model", transport=always_step5)
            rows = [json.loads(line) for line in (Path(result["folder"]) / "turns.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["summary"]["successful"], 4)
        self.assertEqual(result["summary"]["failed"], 1)
        self.assertEqual(result["summary"]["model_switch_count"], 0)
        self.assertEqual(rows[-1]["identity_status"], "mismatch")

    def test_failed_run_reports_consistent_counts_and_suppresses_metrics(self):
        def always_step5(_url, _model, _messages, _api_key, _timeout, **_kwargs):
            return {
                "http_status": 200, "response_model": "step-5", "request_id": "wrong-model",
                "ttft_ms": 1.0, "total_latency_ms": 2.0, "content": "ok", "finish": "stop", "done": True,
                "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
            }
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment({"STEP_PLAN_API_KEY": "secret-key"}, Path(tmp), context_tokens=100, run_id="report-fail", transport=always_step5)
            folder = Path(result["folder"])
            with (folder / "summary.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            overall = next(row for row in rows if row["scope"] == "overall")
            markdown = (folder / "report.md").read_text(encoding="utf-8")
            html = (folder / "report.html").read_text(encoding="utf-8")
            metadata = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(overall["planned"], "16")
        self.assertEqual(overall["attempted"], "5")
        self.assertEqual(overall["successful"], "4")
        self.assertEqual(overall["failed"], "1")
        self.assertEqual(overall["cache_hit_rate"], "")
        self.assertEqual(result["summary"]["model_cache_stats"], {})
        self.assertFalse(any(row["scope"].startswith("model:") for row in rows))
        self.assertEqual(metadata["status"], "failed")
        self.assertIn("metrics are suppressed", markdown)
        self.assertNotIn("Per-model cache statistics", markdown)
        self.assertIn("4 / 16", html)
        self.assertIn("1 失败", html)

    def test_router_non_upstream_response_fails(self):
        def cached(_url, model, _messages, _api_key, _timeout, **_kwargs):
            return {
                "http_status": 200, "response_model": model, "request_id": "cached",
                "router_selected_model": "step5", "router_selected_decision": "step5-static",
                "router_response_path": "cache", "content": "ok",
                "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
            }
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment({}, Path(tmp), target="router", transport=cached, run_id="cached")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["summary"]["failed"], 1)

    def test_failed_usage_does_not_form_cache_metrics(self):
        rows = [{
            "ok": False,
            "identity_status": "mismatch",
            "usage": {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 100}},
        }]
        summary = summarize_records(rows, planned=4)
        self.assertEqual(summary["planned"], 4)
        self.assertEqual(summary["attempted"], 1)
        self.assertEqual(summary["successful"], 0)
        self.assertEqual(summary["failed"], 1)
        self.assertIsNone(summary["cache_hit_rate"])
        self.assertFalse(summary["completed"])

    def test_custom_model_ids_do_not_change_f_policy(self):
        def high_prefix_transport(_url, model, _messages, _api_key, _timeout, **_kwargs):
            result = fake_transport(_url, model, _messages, _api_key, _timeout, **_kwargs)
            result["usage"] = {"prompt_tokens": 1000, "completion_tokens": 0, "total_tokens": 1000}
            return result
        def run(env):
            with tempfile.TemporaryDirectory() as tmp:
                result = run_experiment(env, Path(tmp), context_tokens=100, policies=True, run_id="policy", transport=high_prefix_transport)
                rows = [json.loads(line) for line in (Path(result["folder"]) / "turns.jsonl").read_text(encoding="utf-8").splitlines()]
            return [row["model_key"] for row in rows if row["group"] == "F"]
        default = run({"STEP_PLAN_API_KEY": "secret-key", "STEPTHESIS_MAX_TOKENS": "0"})
        custom = run({"STEP_PLAN_API_KEY": "secret-key", "STEPTHESIS_MAX_TOKENS": "0", "STEP5_MODEL_ID": "custom-step-5", "STEP37_FLASH_MODEL_ID": "custom-flash"})
        self.assertEqual(default, custom)

    def test_same_provider_model_id_is_rejected_before_requests(self):
        with patch("step_router.cache.request_chat") as transport:
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError):
                    run_experiment({
                        "STEP_PLAN_API_KEY": "secret-key",
                        "STEP5_MODEL_ID": "same-model",
                        "STEP37_FLASH_MODEL_ID": "same-model",
                    }, Path(tmp), run_id="same-model")
        self.assertEqual(transport.call_count, 0)

    def test_custom_model_ids_render_correct_html_track(self):
        env = {"STEP_PLAN_API_KEY": "secret-key", "STEP5_MODEL_ID": "custom-step-5", "STEP37_FLASH_MODEL_ID": "custom-flash"}
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment(env, Path(tmp), context_tokens=100, run_id="custom-html", transport=fake_transport)
            html = (Path(result["folder"]) / "report.html").read_text(encoding="utf-8")
        self.assertRegex(html, r'<span class="S" title="[^"]*custom-step-5">')
        self.assertRegex(html, r'<span class="F" title="[^"]*custom-flash">')
        self.assertIn("custom-step-5", html)
        self.assertIn("custom-flash", html)

    def test_repeated_failure_uses_same_group_denominator_in_csv_and_html(self):
        calls = 0
        def fail_fifth(_url, model, _messages, _api_key, _timeout, **_kwargs):
            nonlocal calls
            calls += 1
            if calls == 5:
                return {"http_status": 503, "error": "HTTP 503", "response_model": None, "content": "", "usage": None}
            return fake_transport(_url, model, _messages, _api_key, _timeout, **_kwargs)
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment({"STEP_PLAN_API_KEY": "secret-key"}, Path(tmp), context_tokens=100, repeats=2, run_id="repeat-fail", transport=fail_fifth)
            folder = Path(result["folder"])
            with (folder / "summary.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            group_a = next(row for row in rows if row["scope"] == "A")
            html = (folder / "report.html").read_text(encoding="utf-8")
        self.assertEqual(group_a["planned"], "8")
        self.assertEqual(group_a["attempted"], "4")
        self.assertEqual(group_a["cache_hit_rate"], "")
        self.assertIn("4/8", html)
        self.assertNotIn("75.0%", html)

    def test_missing_key_writes_pending_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment({}, Path(tmp), run_id="pending")
            folder = Path(result["folder"])
            status = json.loads((folder / "turns.jsonl").read_text(encoding="utf-8"))
            report = (folder / "report.md").read_text(encoding="utf-8")
        self.assertEqual(result["status"], "skipped_missing_env")
        self.assertEqual(status["status"], "skipped_missing_env")
        self.assertIn("skipped_missing_env", report)


if __name__ == "__main__":
    unittest.main()
