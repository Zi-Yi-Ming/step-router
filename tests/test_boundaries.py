"""Provider and client keys belong to different connections."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from step_router.cache import run_experiment
from step_router.settings import resolve_api_key, router_base_url, step_plan_base_url
from step_router.verify import MESSAGES, run_verification


class BoundaryTests(unittest.TestCase):
    def test_only_step_plan_receives_provider_key(self):
        for url in ("https://example.org/step_plan/v1", "http://api.stepfun.com/step_plan/v1",
                    "http://127.0.0.1:18080/step_plan/v1"):
            with self.assertRaises(ValueError):
                step_plan_base_url({"STEP_PLAN_BASE_URL": url, "STEP_PLAN_API_KEY": "test-plan"})
        self.assertEqual(resolve_api_key({"STEPTHESIS_API_KEY": "test-research"}), "")
        with self.assertRaises(ValueError):
            router_base_url({"STEP_ROUTER_BASE_URL": "https://example.org/v1"})

    def test_mock_endpoint_requires_dummy_key(self):
        url = "http://host.docker.internal:18080/step_plan/v1"
        cfg = {"STEP_PLAN_API_KEY": "validation-only", "STEP_PLAN_BASE_URL": url}
        self.assertEqual(step_plan_base_url(cfg), url)
        dynamic = "http://127.0.0.1:23456/step_plan/v1"
        self.assertEqual(step_plan_base_url({"STEP_PLAN_API_KEY": "validation-only", "STEP_PLAN_BASE_URL": dynamic}), dynamic)

    def test_fingerprint_only_mock_endpoint_requires_absent_or_dummy_key(self):
        url = "http://host.docker.internal:18080/step_plan/v1"
        with self.assertRaises(ValueError):
            step_plan_base_url({"STEP_PLAN_BASE_URL": url})
        self.assertEqual(
            step_plan_base_url({"STEP_PLAN_BASE_URL": url}, allow_local_mock_without_key=True),
            url,
        )
        with self.assertRaises(ValueError):
            step_plan_base_url(
                {"STEP_PLAN_BASE_URL": url, "STEP_PLAN_API_KEY": "real-looking-secret"},
                allow_local_mock_without_key=True,
            )
        with self.assertRaises(ValueError):
            step_plan_base_url(
                {"STEP_PLAN_BASE_URL": "http://example.org/step_plan/v1"},
                allow_local_mock_without_key=True,
            )

    def test_router_credentials_are_separate(self):
        for key in ("", "test-local"):
            with tempfile.TemporaryDirectory() as tmp, patch("step_router.verify.request_chat") as call:
                call.return_value = {"http_status": 401, "response_model": None,
                                     "router_selected_model": None, "usage": None}
                env = {"STEP_PLAN_API_KEY": "test-plan", "STEP_ROUTER_API_KEY": key}
                path = Path(tmp) / "verify.json"
                baseline = {
                    "passed": True, "http_status": 200, "response_model": "step-5", "error": None,
                    "request": {"model": "step-5", "messages": MESSAGES, "max_tokens": 128, "temperature": 0, "stream": False},
                    "checks": {"http_ok": True, "expected_backend_model": True},
                    "usage": {"prompt_tokens": 1},
                }
                path.write_text(json.dumps({"models": {"step5": {"direct": baseline}}}), encoding="utf-8")
                run_verification(env, path, mode="router", selected="step5")
                self.assertEqual(call.call_args.args[3], key)

    def test_stopped_router_run_reports_correct_target_and_denominator(self):
        def offline(*args, **kwargs):
            return {"http_status": 503, "error": "HTTP 503"}
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment({}, Path(tmp), target="router", transport=offline)
            page = (Path(result["folder"]) / "report.html").read_text(encoding="utf-8")
            self.assertIn("cache-router", page)
            self.assertIn("0 / 16", page)
            self.assertNotIn("cache-direct", page)
