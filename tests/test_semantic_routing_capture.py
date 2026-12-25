from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from scripts import capture_native_semantic_routing as capture


class MockClock:
    def __init__(self) -> None:
        self.seconds = Fraction(0)

    def perf_counter(self) -> Fraction:
        return self.seconds

    def advance_ms(self, milliseconds: float) -> None:
        self.seconds += Fraction(milliseconds) / 1000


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

    def test_save_container_logs_preserves_stdout_and_stderr(self):
        result = type("Result", (), {"returncode": 0, "stdout": "out\n", "stderr": "err\n"})()
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(capture.subprocess, "run", return_value=result) as run:
            path = Path(tmp) / "router.log"
            capture.save_container_logs("container", path)
            self.assertEqual(path.read_text(encoding="utf-8"), "out\nerr\n")
            run.assert_called_once_with(
                ["docker", "logs", "container"], capture_output=True, text=True,
                encoding="utf-8", errors="replace",
            )

    def test_router_replay_events_parses_only_completed_events(self):
        complete = json.dumps({"msg": "router_replay_complete", "signal_values": {"complexity:difficulty": 0.8}})
        other = json.dumps({"msg": "routing_decision", "decision": "flash-easy"})
        result = type("Result", (), {"returncode": 0, "stdout": other + "\n" + complete + "\n", "stderr": ""})()
        with patch.object(capture.subprocess, "run", return_value=result):
            events = capture.router_replay_events("container")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["msg"], "router_replay_complete")

    def test_semantic_readiness_probe_requires_observed_complexity_signal(self):
        with patch.object(capture, "capture_one", return_value={"status": "ok", "signal_status": "ok"}) as capture_one:
            record = capture.wait_semantic_signal_ready(
                "container", 8899, Path("mock.jsonl"), "run-1", "step-router-semantic",
                timeout=0.1, poll_interval=0.001,
            )
        self.assertEqual(record["status"], "ok")
        capture_one.assert_called_once()

    def test_semantic_readiness_probe_times_out_when_signal_is_absent(self):
        with patch.object(capture, "capture_one", return_value={"status": "ok"}), \
                self.assertRaises(TimeoutError):
            capture.wait_semantic_signal_ready(
                "container", 8899, Path("mock.jsonl"), "run-1", "step-router-semantic",
                timeout=0.002, poll_interval=0.001,
            )

    def test_validate_semantic_replay_event_requires_signal_and_decision_agreement(self):
        valid = {
            "msg": "router_replay_complete",
            "original_model": "step-router-semantic",
            "decision": "flash-easy",
            "selected_model": "step37-flash",
            "signal_values": {
                "complexity:difficulty": 0.8,
                "complexity:difficulty:easy": 0.8,
                "complexity:difficulty:medium": 0.1,
                "complexity:difficulty:hard": 0.1,
            },
        }
        result = capture.validate_semantic_replay_event(valid, "flash-easy", "step37-flash")
        self.assertEqual(result["predicted_difficulty"], "easy")
        self.assertFalse(result["fallback_used"])
        for mutation in (
            {"signal_values": None},
            {"signal_values": {"complexity:difficulty:easy": 0.8}},
            {"decision": "step5-default"},
            {"selected_model": "step5"},
        ):
            with self.subTest(mutation=mutation), self.assertRaisesRegex(ValueError, "semantic"):
                capture.validate_semantic_replay_event({**valid, **mutation}, "flash-easy", "step37-flash")

    def test_capture_one_rejects_http_200_default_without_complexity(self):
        mock_record = {"model": "mock-step-5", "body": {"model": "mock-step-5"}}
        headers = {
            "x-vsr-selected-model": "step5",
            "x-vsr-selected-decision": "step5-default",
            "x-vsr-response-path": "upstream",
        }
        fallback_event = {
            "msg": "router_replay_complete",
            "original_model": "step-router-semantic",
            "decision": "step5-default",
            "selected_model": "step5",
            "signal_values": None,
        }
        with patch.object(capture, "read_records", side_effect=[[], [mock_record]]), \
                patch.object(capture, "post_chat", return_value=(200, headers, "{}")), \
                patch.object(capture, "summarize_response", return_value={"model": "mock-step-5"}), \
                patch.object(capture, "router_replay_events", side_effect=[[], [fallback_event]]):
            record = capture.capture_one(
                8899,
                {"id": "case-1", "messages": [{"role": "user", "content": "hello"}], "tools": []},
                Path("mock.jsonl"),
                "run-1",
                entrypoint="step-router-semantic",
                container_name="container",
            )
        self.assertEqual(record["status"], "error")
        self.assertEqual(record["failure_stage"], "semantic_signal_validation")
        self.assertTrue(record["fallback_used"])
        self.assertEqual(record["signal_status"], "missing")

    def test_capture_one_explicit_cases_do_not_require_semantic_signal(self):
        cases = {
            case["id"]: case
            for case in capture.load_cases(capture.ROOT / "tests" / "fixtures" / "semantic_routing" / "cases.json", "test")
        }
        expected = {
            "sr-042": ("step-5-explicit", "step5", "step5-static", "mock-step-5"),
            "sr-054": ("step-5-explicit", "step5", "step5-static", "mock-step-5"),
            "sr-093": ("step-3.7-flash-explicit", "step37-flash", "flash-static", "mock-flash"),
            "sr-096": ("step-5-explicit", "step5", "step5-static", "mock-step-5"),
        }
        for case_id, (requested_model, selected_model, decision, provider_model) in expected.items():
            with self.subTest(case_id=case_id):
                mock_record = {"model": provider_model, "body": {"model": provider_model}}
                headers = {
                    "x-vsr-selected-model": selected_model,
                    "x-vsr-selected-decision": decision,
                    "x-vsr-response-path": "upstream",
                }
                with patch.object(capture, "read_records", side_effect=[[], [mock_record]]), \
                        patch.object(capture, "post_chat", return_value=(200, headers, "{}")), \
                        patch.object(capture, "summarize_response", return_value={"model": provider_model}), \
                        patch.object(capture, "router_replay_events", return_value=[]) as replay_events:
                    record = capture.capture_one(
                        8899,
                        cases[case_id],
                        Path("mock.jsonl"),
                        "run-1",
                        entrypoint="step-router-semantic",
                        container_name="container",
                    )
                self.assertEqual(record["status"], "ok", record["error"])
                self.assertEqual(record["requested_model"], requested_model)
                self.assertEqual(record["selected_model"], requested_model.removesuffix("-explicit"))
                self.assertEqual(record["selected_decision"], decision)
                self.assertEqual(record["response_path"], "upstream")
                self.assertEqual(record["signal_status"], "not_applicable")
                self.assertIs(record["fallback_used"], False)
                self.assertEqual(record["execution_kind"], "native_rule_with_mock_upstream")
                replay_events.assert_not_called()

    def test_capture_one_automatic_semantic_case_requires_valid_complete_signal(self):
        mock_record = {"model": "mock-flash", "body": {"model": "mock-flash"}}
        headers = {
            "x-vsr-selected-model": "step37-flash",
            "x-vsr-selected-decision": "flash-easy",
            "x-vsr-response-path": "upstream",
        }
        event = {
            "msg": "router_replay_complete",
            "original_model": "step-router-semantic",
            "decision": "flash-easy",
            "selected_model": "step37-flash",
            "signal_values": {
                "complexity:difficulty": 0.8,
                "complexity:difficulty:easy": 0.8,
                "complexity:difficulty:medium": 0.1,
                "complexity:difficulty:hard": 0.1,
            },
        }
        with patch.object(capture, "read_records", side_effect=[[], [mock_record]]), \
                patch.object(capture, "post_chat", return_value=(200, headers, "{}")), \
                patch.object(capture, "summarize_response", return_value={"model": "mock-flash"}), \
                patch.object(capture, "router_replay_events", side_effect=[[], [event]]):
            record = capture.capture_one(
                8899,
                {"id": "auto-1", "messages": [{"role": "user", "content": "hello"}], "tools": []},
                Path("mock.jsonl"),
                "run-1",
                entrypoint="step-router-semantic",
                container_name="container",
            )
        self.assertEqual(record["status"], "ok", record["error"])
        self.assertEqual(record["requested_model"], "step-router-semantic")
        self.assertEqual(record["signal_status"], "ok")
        self.assertIs(record["fallback_used"], False)
        self.assertEqual(record["execution_kind"], "native_model_runtime_with_mock_upstream")

    def test_capture_one_latency_excludes_all_pre_request_work(self):
        clock = MockClock()
        mock_record = {"model": "mock-flash", "body": {"model": "mock-flash"}}
        headers = {
            "x-vsr-selected-model": "step37-flash",
            "x-vsr-selected-decision": "flash-easy",
            "x-vsr-response-path": "upstream",
        }
        event = {
            "msg": "router_replay_complete",
            "original_model": "step-router-semantic",
            "decision": "flash-easy",
            "selected_model": "step37-flash",
            "signal_values": {
                "complexity:difficulty:easy": 0.8,
                "complexity:difficulty:medium": 0.1,
                "complexity:difficulty:hard": 0.1,
            },
        }
        real_request_body = capture.request_body_for_case
        real_canonical_hash = capture.canonical_hash
        hash_calls = 0

        def request_body(*args, **kwargs):
            clock.advance_ms(30)
            return real_request_body(*args, **kwargs)

        def canonical_hash(value):
            nonlocal hash_calls
            hash_calls += 1
            if hash_calls == 1:
                clock.advance_ms(20)
            return real_canonical_hash(value)

        def read_records(path):
            if not read_records.called:
                read_records.called = True
                clock.advance_ms(5)
                return []
            clock.advance_ms(7)
            return [mock_record]

        read_records.called = False
        replay_calls = 0

        def replay_events(container_name):
            nonlocal replay_calls
            replay_calls += 1
            clock.advance_ms(80)
            return [] if replay_calls == 1 else [event]

        def post_chat(port, body):
            clock.advance_ms(10)
            return 200, headers, "{}"

        with patch.object(capture.time, "perf_counter", side_effect=clock.perf_counter), \
                patch.object(capture, "request_body_for_case", side_effect=request_body), \
                patch.object(capture, "canonical_hash", side_effect=canonical_hash), \
                patch.object(capture, "read_records", side_effect=read_records), \
                patch.object(capture, "router_replay_events", side_effect=replay_events), \
                patch.object(capture, "post_chat", side_effect=post_chat), \
                patch.object(capture, "summarize_response", return_value={"model": "mock-flash"}):
            record = capture.capture_one(
                8899,
                {"id": "auto-timing", "messages": [{"role": "user", "content": "hello"}], "tools": []},
                Path("mock.jsonl"),
                "run-1",
                entrypoint="step-router-semantic",
                container_name="container",
            )
        self.assertEqual(record["status"], "ok", record["error"])
        self.assertEqual(record["latency_ms"], 10.0)

    def test_capture_one_post_request_log_failure_keeps_http_latency(self):
        clock = MockClock()
        mock_record = {"model": "mock-flash", "body": {"model": "mock-flash"}}
        headers = {
            "x-vsr-selected-model": "step37-flash",
            "x-vsr-selected-decision": "flash-easy",
            "x-vsr-response-path": "upstream",
        }
        replay_calls = 0

        def replay_events(container_name):
            nonlocal replay_calls
            replay_calls += 1
            clock.advance_ms(80)
            if replay_calls == 1:
                return []
            raise RuntimeError("docker log read failed")

        def post_chat(port, body):
            clock.advance_ms(10)
            return 200, headers, "{}"

        with patch.object(capture.time, "perf_counter", side_effect=clock.perf_counter), \
                patch.object(capture, "read_records", side_effect=[[], [mock_record]]), \
                patch.object(capture, "router_replay_events", side_effect=replay_events), \
                patch.object(capture, "post_chat", side_effect=post_chat), \
                patch.object(capture, "summarize_response", return_value={"model": "mock-flash"}):
            record = capture.capture_one(
                8899,
                {"id": "auto-log-failure", "messages": [{"role": "user", "content": "hello"}], "tools": []},
                Path("mock.jsonl"),
                "run-1",
                entrypoint="step-router-semantic",
                container_name="container",
            )
        self.assertEqual(record["status"], "error")
        self.assertEqual(record["failure_stage"], "routing_or_upstream_validation")
        self.assertIn("docker log read failed", record["error"])
        self.assertEqual(record["latency_ms"], 10.0)

    def test_capture_one_timeout_keeps_http_latency(self):
        clock = MockClock()

        def replay_events(container_name):
            clock.advance_ms(80)
            return []

        def post_chat(port, body):
            clock.advance_ms(10)
            raise TimeoutError("request timed out")

        with patch.object(capture.time, "perf_counter", side_effect=clock.perf_counter), \
                patch.object(capture, "read_records", return_value=[]), \
                patch.object(capture, "router_replay_events", side_effect=replay_events), \
                patch.object(capture, "post_chat", side_effect=post_chat):
            record = capture.capture_one(
                8899,
                {"id": "auto-timeout", "messages": [{"role": "user", "content": "hello"}], "tools": []},
                Path("mock.jsonl"),
                "run-1",
                entrypoint="step-router-semantic",
                container_name="container",
            )
        self.assertEqual(record["status"], "timeout")
        self.assertEqual(record["failure_stage"], "routing_or_upstream_validation")
        self.assertIn("request timed out", record["error"])
        self.assertEqual(record["latency_ms"], 10.0)

    def test_capture_one_explicit_case_rejects_non_static_decision(self):
        mock_record = {"model": "mock-flash", "body": {"model": "mock-flash"}}
        headers = {
            "x-vsr-selected-model": "step37-flash",
            "x-vsr-selected-decision": "flash-easy",
            "x-vsr-response-path": "upstream",
        }
        event = {
            "msg": "router_replay_complete",
            "original_model": "step-router-semantic",
            "decision": "flash-easy",
            "selected_model": "step37-flash",
            "signal_values": {
                "complexity:difficulty:easy": 0.8,
                "complexity:difficulty:medium": 0.1,
                "complexity:difficulty:hard": 0.1,
            },
        }
        with patch.object(capture, "read_records", side_effect=[[], [mock_record]]), \
                patch.object(capture, "post_chat", return_value=(200, headers, "{}")), \
                patch.object(capture, "summarize_response", return_value={"model": "mock-flash"}), \
                patch.object(capture, "router_replay_events", side_effect=[[], [event]]):
            record = capture.capture_one(
                8899,
                {
                    "id": "explicit-wrong-decision",
                    "messages": [{"role": "user", "content": "hello"}],
                    "tools": [],
                    "explicit_model": "step-5",
                },
                Path("mock.jsonl"),
                "run-1",
                entrypoint="step-router-semantic",
                container_name="container",
            )
        self.assertEqual(record["status"], "error")
        self.assertEqual(record["failure_stage"], "routing_or_upstream_validation")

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

    def test_capture_one_stamps_requested_technical_repeat(self):
        mock_record = {"model": "mock-step-5", "body": {"model": "mock-step-5"}}
        headers = {
            "x-vsr-selected-model": "step5",
            "x-vsr-selected-decision": "step5-default",
            "x-vsr-response-path": "upstream",
        }
        with patch.object(capture, "read_records", side_effect=[[], [mock_record]]), \
                patch.object(capture, "post_chat", return_value=(200, headers, "{}")), \
                patch.object(capture, "summarize_response", return_value={"model": "mock-step-5"}):
            record = capture.capture_one(
                8899,
                {"id": "case-1", "messages": [{"role": "user", "content": "hello"}], "tools": []},
                Path("mock.jsonl"),
                "run-1",
                repeat_index=2,
            )
        self.assertEqual(record["repeat_index"], 2)

    def test_warmup_uses_fixed_states_and_does_not_return_measurements(self):
        cases = [{"id": state, "messages": [{"role": "user", "content": state}], "tools": []}
                 for state in capture.WARMUP_STATES]
        warmup_record = {"id": capture.WARMUP_STATES[0], "status": "ok", "latency_ms": 1.0}
        with patch.object(capture, "capture_one", return_value=warmup_record) as capture_one:
            records = capture.run_warmup(
                8899, cases, Path("mock.jsonl"), "run-1", "step-router-semantic", 1,
            )
        self.assertEqual(records, [warmup_record])
        capture_one.assert_called_once_with(
            8899, cases[0], Path("mock.jsonl"), "run-1", entrypoint="step-router-semantic", repeat_index=0,
            container_name=None,
        )

    def test_warmup_rejects_failed_or_oversized_requests(self):
        cases = [{"id": "case-1", "messages": [], "tools": []}]
        with patch.object(capture, "capture_one", return_value={"status": "error"}):
            with self.assertRaisesRegex(RuntimeError, "warmup failed"):
                capture.run_warmup(8899, cases, Path("mock.jsonl"), "run-1", "step-router", 1)
        with patch.object(capture, "capture_one") as capture_one:
            with self.assertRaisesRegex(ValueError, "warmup"):
                capture.run_warmup(8899, cases, Path("mock.jsonl"), "run-1", "step-router", 2)
            capture_one.assert_not_called()

    def test_main_passes_warmup_and_repeat_index_to_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dataset = self.dataset(folder)
            metadata = {"failed": 0}
            with patch.object(capture, "run_capture", return_value=metadata) as run_capture, \
                    contextlib.redirect_stdout(io.StringIO()):
                code = capture.main([
                    "--dataset", str(dataset),
                    "--output-dir", str(folder / "out"),
                    "--split", "test",
                    "--warmup", "3",
                    "--repeat-index", "2",
                ])
            self.assertEqual(code, 0)
            self.assertEqual(run_capture.call_args.kwargs["warmup"], 3)
            self.assertEqual(run_capture.call_args.kwargs["repeat_index"], 2)

    def test_main_rejects_negative_warmup_or_repeat_before_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dataset = self.dataset(folder)
            for extra in (["--warmup", "-1"], ["--repeat-index", "-1"]):
                with self.subTest(extra=extra), \
                        patch.object(capture, "run_capture") as run_capture, \
                        contextlib.redirect_stderr(io.StringIO()), \
                        self.assertRaises(SystemExit) as raised:
                    capture.main([
                        "--dataset", str(dataset),
                        "--output-dir", str(folder / "out"),
                        "--split", "test",
                        *extra,
                    ])
                self.assertEqual(raised.exception.code, 2)
                run_capture.assert_not_called()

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
