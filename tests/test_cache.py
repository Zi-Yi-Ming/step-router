from __future__ import annotations

import csv
import json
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
        "total_latency_ms": 20.0,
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
            {"usage": {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 100}}},
            {"usage": {"prompt_tokens": 300, "prompt_tokens_details": {"cached_tokens": 0}}},
        ]
        summary = summarize_records(rows)
        self.assertAlmostEqual(summary["cache_hit_rate"], 0.25)
        self.assertEqual(summary["uncached_tokens"], 300)

    def test_missing_cache_is_unobservable(self):
        summary = summarize_records([{"usage": {"prompt_tokens": 100}}])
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
        with patch("step_router.cache.request_chat", return_value={
            "http_status": 200, "response_model": "step-5", "request_id": "real-mock",
            "ttft_ms": 1.0, "total_latency_ms": 2.0, "content": "ok",
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        }) as transport:
            with tempfile.TemporaryDirectory() as tmp:
                result = run_experiment({"STEP_PLAN_API_KEY": "secret-key"}, Path(tmp), context_tokens=100, run_id="real-default")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(transport.call_count, 16)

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
