import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

from step_router import client
from step_router.__main__ import main, run_group
from step_router.experiment import (
    ALIAS, STEP, FLASH, fixture, select_model, summarize, transcript,
)


class PolicyTests(unittest.TestCase):
    def test_cold_flash_vs_warm_step(self):
        pick, prices = select_model(.2, 31000, {STEP: 30000}, 0)
        self.assertEqual(pick.model, STEP)
        self.assertAlmostEqual(prices[STEP], .028)
        self.assertAlmostEqual(prices[FLASH], .04185)
        self.assertEqual(select_model(.2, 31000, {STEP: 30000}, 2048)[0].model, FLASH)

    def test_floor_and_bad_inputs(self):
        self.assertEqual(select_model(.7, 5000, {FLASH: 5000})[0].model, STEP)
        for params in [(.2, 30, {STEP: 31}), (1.1, 30, {}), (float("nan"), 30, {})]:
            with self.assertRaises(ValueError):
                select_model(*params)

    def test_prefix_is_append_only_and_independent(self):
        base = fixture("a", 1)
        self.assertNotEqual(base[0], fixture("b", 1)[0])
        for i in range(3):
            earlier = transcript(base, i)
            self.assertEqual(earlier, transcript(base, i + 1)[:len(earlier)])

    def test_switch_back(self):
        rows = list(run_group("simulation", "C", None, "test", 8, {}))
        self.assertEqual([r["cached"] for r in rows], [0, 8192, 0, 8224])
        self.assertEqual(summarize(rows)[0]["switches"], 2)
        self.assertTrue(all(r["ttft_ms"] is None for r in rows))

    def test_weighted_rate_missing_and_failure(self):
        rows = list(run_group("simulation", "D", None, "test", 8, {}))
        self.assertAlmostEqual(summarize(rows)[0]["hit_rate"], 16416 / 32960)
        rows[0]["cached"] = None
        self.assertIsNone(summarize(rows)[0]["hit_rate"])
        rows[0]["cached"] = 0
        rows[0]["ok"] = False
        self.assertIsNone(summarize(rows)[0]["hit_rate"])


def events(model=STEP):
    chunks = [
        {"model": model, "choices": [{"delta": {"role": "assistant"}}]},
        {"choices": [{"delta": {"reasoning_content": "hidden"}}]},
        {"choices": [{"delta": {"content": "OK"}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 10,
          "prompt_tokens_details": {"cached_tokens": 80},
          "completion_tokens_details": {"reasoning_tokens": 6}}},
    ]
    return [b": ping", b""] + [b"data: " + json.dumps(c).encode() for c in chunks] + [b"data: [DONE]"]


def connect(mock_conn, model=STEP, status=200, headers=None):
    res = mock_conn.return_value.getresponse.return_value
    res.status = status
    res.getheader.side_effect = (headers or {}).get
    res.__iter__.return_value = events(model)
    return mock_conn.return_value


class ClientTests(unittest.TestCase):
    def test_sse(self):
        with patch.object(client, "perf_counter", side_effect=[10, 10.1, 10.2]):
            data = client.parse_stream(events(), 10)
        self.assertEqual((data["first_delta_ms"], data["ttft_ms"]), (100, 200))
        self.assertEqual((data["cached"], data["reasoning"]), (80, 6))
        self.assertNotIn("hidden", json.dumps(data))

    def test_stream_timing_is_collected_during_iteration(self):
        lines = [
            b'data: {"model":"step-5","choices":[{"delta":{"role":"assistant"}}]}',
            b'data: {"model":"step-5","choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}',
            b'data: [DONE]',
        ]
        data = client.parse_stream(lines, 0, collect_timing=True)
        self.assertIsNotNone(data["sse_first_data_ms"])
        self.assertIsNotNone(data["sse_last_data_ms"])
        self.assertGreaterEqual(data["sse_last_data_ms"], data["sse_first_data_ms"])
        self.assertGreaterEqual(data["first_delta_ms"], data["sse_first_data_ms"])
        self.assertLessEqual(data["first_delta_ms"], data["sse_last_data_ms"] + 0.01)

    @patch("step_router.client.http.client.HTTPSConnection")
    def test_reasoning_effort_payload_is_optional(self, conn):
        connect(conn)
        client.request_chat("https://api.stepfun.com/step_plan/v1/chat/completions", STEP, [], "test-key", 5, stream=True)
        default_body = json.loads(conn.return_value.request.call_args.kwargs["body"])
        self.assertNotIn("reasoning_effort", default_body)
        connect(conn)
        client.request_chat("https://api.stepfun.com/step_plan/v1/chat/completions", STEP, [], "test-key", 5, stream=True, reasoning_effort="high")
        high_body = json.loads(conn.return_value.request.call_args.kwargs["body"])
        self.assertEqual(high_body["reasoning_effort"], "high")

    def test_stream_error_event_after_content_is_not_success(self):
        lines = [
            b'data: {"model":"step-5","choices":[{"delta":{"content":"partial"}}]}',
            b'data: {"error":{"message":"server error"}}',
            b'data: [DONE]',
        ]
        data = client.parse_stream(lines, 0)
        self.assertIn("server error", data["error"])
        self.assertEqual(data["content"], "partial")

    def test_missing_or_invalid_cache_is_not_zero(self):
        for val in (None, -1, 101, False):
            data = client.usage_fields({"prompt_tokens": 100,
                                        "prompt_tokens_details": {"cached_tokens": val}})
            self.assertIsNone(data["cached"])

    @patch("step_router.client.http.client.HTTPSConnection")
    def test_connection_error_is_safe(self, conn):
        conn.return_value.request.side_effect = OSError("down")
        data = client.call("direct", STEP, [], "test", "test-key")
        self.assertFalse(data["ok"])
        self.assertIsNone(data["status"])
        self.assertEqual(data["error"], "OSError")

    @patch("step_router.client.http.client.HTTPSConnection")
    def test_plan_only_and_no_redirect(self, conn):
        instance = connect(conn, status=307)
        data = client.call("direct", STEP, [], "test", "test-key")
        self.assertFalse(data["ok"])
        self.assertEqual(data["status"], 307)
        self.assertEqual(conn.call_args.args[0], "api.stepfun.com")
        self.assertEqual(instance.request.call_count, 1)
        self.assertEqual(instance.request.call_args.args[1], "/step_plan/v1/chat/completions")
        self.assertNotIn("test-key", json.dumps(data))

    @patch("step_router.client.http.client.HTTPConnection")
    def test_router_path_and_identity(self, conn):
        instance = connect(conn, model=ALIAS[FLASH], headers={
            "x-vsr-selected-model": "step37-flash", "x-vsr-selected-decision": "flash-static",
            "x-vsr-response-path": "upstream"})
        data = client.call("router", FLASH, [], "test-session", "")
        self.assertTrue(data["ok"])
        self.assertEqual(instance.request.call_args.args[1], "/v1/chat/completions")
        options = instance.request.call_args.kwargs
        self.assertEqual(json.loads(options["body"])["model"], ALIAS[FLASH])
        self.assertNotIn("Authorization", options["headers"])
        self.assertEqual(options["headers"]["x-session-id"], "test-session")
        self.assertEqual(data["decision"], "flash-static")

    @patch("step_router.client.http.client.HTTPConnection")
    def test_wrong_model_or_truncated_stream(self, conn):
        instance = connect(conn)
        self.assertFalse(client.call("router", FLASH, [], "x", "")["ok"])
        instance.getresponse.return_value.__iter__.return_value = events()[:-1]
        data = client.call("router", STEP, [], "x", "")
        self.assertEqual(data["error"], "incomplete stream")


class CliTests(unittest.TestCase):
    @patch("step_router.client.credentials", side_effect=AssertionError)
    @patch("step_router.client.call", side_effect=AssertionError)
    def test_offline_and_dry_run(self, *_):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as stdout:
            for cmd in ("smoke", "probe"):
                self.assertEqual(main([cmd, "--out", tmp]), 0)
            self.assertIn("16 planned requests | 0 sent", stdout.getvalue())
            self.assertFalse(list(Path(tmp).iterdir()))
            self.assertEqual(main(["demo", "--out", tmp]), 0)
            folder, = Path(tmp).iterdir()
            self.assertEqual(len((folder / "turns.jsonl").read_text().splitlines()), 24)
            self.assertIn("离线模拟", (folder / "report.html").read_text(encoding="utf-8"))

    @patch("step_router.client.credentials", return_value={"direct": "test-key"})
    @patch("step_router.client.http.client.HTTPSConnection")
    def test_real_mode_stops_first_error(self, conn, _):
        connect(conn, status=401)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(main(["probe", "--live", "--out", tmp]), 1)
            self.assertEqual(conn.call_count, 1)
            path, = Path(tmp).glob("*/turns.jsonl")
            self.assertNotIn("test-key", path.read_text())
            record = json.loads(path.read_text())
            self.assertEqual(record["http_status"], 401)
            self.assertEqual(record["status"], "error")


if __name__ == "__main__":
    unittest.main()
