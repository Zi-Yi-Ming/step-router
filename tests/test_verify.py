from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from step_router.verify import run_verification


def response(model):
    return {
        "http_status": 200,
        "response_model": model,
        "request_id": "test-request",
        "request_url_path": "/step_plan/v1/chat/completions",
        "router_selected_model": None,
        "router_selected_decision": None,
        "router_response_path": None,
        "content": "def merge_sorted_lists(a, b): return sorted(a + b)",
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        "error": None,
    }


class VerifyTests(unittest.TestCase):
    def test_direct_only_skips_router(self):
        with patch("step_router.verify.request_chat", return_value=response("step-5")) as transport:
            with tempfile.TemporaryDirectory() as tmp:
                report = run_verification({"STEP_PLAN_API_KEY": "secret-key"}, Path(tmp) / "result.json", mode="direct", selected="step5")
        self.assertEqual(transport.call_count, 1)
        self.assertTrue(report["models"]["step5"]["direct"]["passed"])
        self.assertEqual(report["models"]["step5"]["router"]["status"], "not_run")

    def test_router_only_reuses_direct_result(self):
        saved = {"path": "A_direct_step5", "passed": True, "http_status": 200, "usage": {"prompt_tokens": 10}}
        routed = response("step-5")
        routed.update({"router_selected_model": "step5", "router_selected_decision": "step5-static", "router_response_path": "upstream"})
        with patch("step_router.verify.request_chat", return_value=routed):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "result.json"
                path.write_text(json.dumps({"models": {"step5": {"direct": saved}}}), encoding="utf-8")
                report = run_verification({"STEP_PLAN_API_KEY": "secret-key"}, path, mode="router", selected="step5")
        self.assertEqual(report["models"]["step5"]["direct"], saved)
        self.assertTrue(report["models"]["step5"]["router"]["passed"])
        self.assertEqual(report["summary"]["reused_direct"], ["step5"])

    def test_missing_key_is_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = run_verification({}, Path(tmp) / "result.json", mode="direct", selected="both")
        self.assertEqual(report["status"], "skipped_missing_env")
        self.assertEqual(report["missing"], ["STEP_PLAN_API_KEY"])


if __name__ == "__main__":
    unittest.main()
