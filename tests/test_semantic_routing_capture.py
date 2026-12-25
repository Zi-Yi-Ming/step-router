from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import capture_native_semantic_routing as capture


class NativeSemanticCaptureTests(unittest.TestCase):
    def dataset(self, folder: Path) -> Path:
        path = folder / "cases.json"
        path.write_text(json.dumps({
            "schema_version": 1,
            "dataset_version": "test-v1",
            "source": "synthetic",
            "seed": 1,
            "cases": [
                {
                    "id": "auto-1",
                    "family_id": "family-1",
                    "split": "test",
                    "messages": [{"role": "user", "content": "Translate this sentence."}],
                    "tools": [],
                    "explicit_model": None,
                    "difficulty": "easy",
                    "preferred_model": "step-3.7-flash",
                },
                {
                    "id": "explicit-1",
                    "family_id": "family-2",
                    "split": "test",
                    "messages": [{"role": "user", "content": "Use Step 5."}],
                    "tools": [],
                    "explicit_model": "step-5",
                    "difficulty": "hard",
                    "preferred_model": "step-5",
                },
            ],
        }), encoding="utf-8")
        return path

    def test_request_body_uses_explicit_alias_and_ignores_labels(self):
        case = {
            "id": "x",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [{"type": "function", "function": {"name": "lookup"}}],
            "explicit_model": None,
            "difficulty": "hard",
            "preferred_model": "step-5",
        }
        body = capture.request_body_for_case(case)
        self.assertEqual(body["model"], "step-router")
        self.assertEqual(body["messages"], case["messages"])
        self.assertEqual(body["tools"], case["tools"])
        self.assertNotIn("difficulty", body)
        self.assertNotIn("preferred_model", body)
        case["explicit_model"] = "step-3.7-flash"
        self.assertEqual(capture.request_body_for_case(case)["model"], "step-3.7-flash-explicit")

    def test_request_body_supports_experimental_entrypoint(self):
        case = {"messages": [{"role": "user", "content": "hello"}], "tools": [], "explicit_model": None}
        self.assertEqual(
            capture.request_body_for_case(case, entrypoint="step-router-semantic")["model"],
            "step-router-semantic",
        )


    def test_selection_mapping_rejects_unknown_logical_model(self):
        self.assertEqual(capture.public_model({"x-vsr-selected-model": "step5"}), "step-5")
        self.assertEqual(capture.public_model({"x-vsr-selected-model": "step37-flash"}), "step-3.7-flash")
        with self.assertRaises(ValueError):
            capture.public_model({"x-vsr-selected-model": "other"})

    def test_wait_runtime_ready_checks_container_logs(self):
        ready = '{"event":"deployment_readiness_changed","ready":true,"state":"ready"}'
        with patch.object(capture.subprocess, "run", return_value=type("Result", (), {"returncode": 0, "stdout": "", "stderr": ready})()):
            self.assertTrue(capture.wait_runtime_ready("container", timeout=0.1, poll_interval=0.001))
        with patch.object(capture.subprocess, "run", return_value=type("Result", (), {"returncode": 0, "stdout": "", "stderr": "starting"})()):
            with self.assertRaises(TimeoutError):
                capture.wait_runtime_ready("container", timeout=0.002, poll_interval=0.001)

    def test_start_capture_router_preserves_experimental_template(self):
        template = Path("experimental.yaml")
        with patch.object(capture.router, "start_router", return_value=0) as start:
            capture.start_capture_router(
                {"STEP_PLAN_API_KEY": "validation-only"},
                "container",
                Path("config-dir"),
                template,
                8899,
                "run-1",
            )
        self.assertEqual(start.call_args.kwargs["template_path"], template)

    def test_load_cases_rejects_duplicate_ids_and_filters_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.dataset(Path(tmp))
            self.assertEqual(len(capture.load_cases(path, "test")), 2)
            self.assertEqual(capture.load_cases(path, "development"), [])
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["cases"][1]["id"] = payload["cases"][0]["id"]
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                capture.load_cases(path, "all")

    def test_success_record_has_native_provenance_and_public_model(self):
        record = capture.result_record(
            "case-1",
            status="ok",
            headers={"x-vsr-selected-model": "step5", "x-vsr-selected-decision": "step5-default"},
            latency_ms=12.5,
            provider_model="mock-step-5",
            run_id="run-1",
            repeat_index=0,
            requested_model="step-router",
            request_hash="request-sha",
            upstream_request_hash="upstream-sha",
            response_hash="response-sha",
            response_model="mock-step-5",
            http_status=200,
            upstream_log_index=3,
        )
        self.assertEqual(record["selected_model"], "step-5")
        self.assertEqual(record["selected_decision"], "step5-default")
        self.assertEqual(record["source"], "native-router-v0.5.0")
        self.assertEqual(record["provider_model"], "mock-step-5")
        self.assertEqual(record["latency_ms"], 12.5)
        self.assertEqual(record["run_id"], "run-1")
        self.assertEqual(record["repeat_index"], 0)
        self.assertEqual(record["requested_model"], "step-router")
        self.assertEqual(record["request_hash"], "request-sha")
        self.assertEqual(record["upstream_request_hash"], "upstream-sha")
        self.assertEqual(record["response_hash"], "response-sha")
        self.assertEqual(record["response_model"], "mock-step-5")
        self.assertEqual(record["http_status"], 200)
        self.assertEqual(record["upstream_log_index"], 3)
        self.assertEqual(record["execution_kind"], "native_rule_with_mock_upstream")
        self.assertEqual(record["upstream_kind"], "mock")
        self.assertIs(record["real_step_plan"], False)
        self.assertEqual(record["routing_status"], "ok")
        self.assertEqual(record["upstream_status"], "ok")

    def test_dry_run_does_not_call_docker(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dataset = self.dataset(folder)
            output = io.StringIO()
            with patch.object(capture.subprocess, "run", side_effect=AssertionError("docker must not run")):
                with contextlib.redirect_stdout(output):
                    code = capture.main([
                        "--dataset", str(dataset),
                        "--output-dir", str(folder / "out"),
                        "--split", "test",
                        "--entrypoint", "step-router-semantic",
                        "--dry-run",
                    ])
            self.assertEqual(code, 0)
            plan = json.loads(output.getvalue())
            self.assertEqual(plan["status"], "dry_run")
            self.assertEqual([row["id"] for row in plan["requests"]], ["auto-1", "explicit-1"])
            self.assertEqual(plan["entrypoint"], "step-router-semantic")
            self.assertFalse((folder / "out").exists())


if __name__ == "__main__":
    unittest.main()
