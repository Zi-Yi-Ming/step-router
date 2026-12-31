from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from scripts.mock_step_plan import (
    MockStepPlanHandler,
    authorization_fingerprint,
    build_messages_response,
    build_messages_stream_chunks,
)


TOOL = {
    "name": "lookup",
    "description": "Look up a term",
    "input_schema": {"type": "object", "properties": {"term": {"type": "string"}}},
}


def tool_result(is_error: bool) -> dict:
    return {
        "role": "user",
        "content": [{
            "type": "tool_result", "tool_use_id": "call_mock_1",
            "content": "not found" if is_error else "found", "is_error": is_error,
        }],
    }


class MessagesMockTests(unittest.TestCase):
    def test_text_response_uses_anthropic_shape(self):
        response = build_messages_response({
            "model": "mock-step-5", "messages": [{"role": "user", "content": "hello"}],
        })
        self.assertEqual(response["type"], "message")
        self.assertEqual(response["role"], "assistant")
        self.assertEqual(response["stop_reason"], "end_turn")
        self.assertEqual(response["content"], [{"type": "text", "text": "def merge_sorted_lists(a, b):\n    return sorted(a + b)"}])
        self.assertEqual(response["usage"], {"input_tokens": 20, "output_tokens": 8})

    def test_tool_call_and_error_result_use_native_content_blocks(self):
        response = build_messages_response({
            "model": "mock-step-5", "messages": [{"role": "user", "content": "lookup"}],
            "tools": [TOOL], "tool_choice": {"type": "auto"},
        })
        self.assertEqual(response["stop_reason"], "tool_use")
        self.assertEqual(response["content"][0]["id"], "call_mock_1")
        self.assertEqual(response["content"][0]["name"], "lookup")
        self.assertEqual(response["content"][0]["input"], {"term": "mock"})
        final = build_messages_response({
            "model": "mock-step-5", "messages": [tool_result(True)], "tools": [TOOL],
        })
        self.assertEqual(final["stop_reason"], "end_turn")
        self.assertEqual(final["content"][0]["text"], "mock tool result received")

    def test_stream_emits_message_lifecycle_and_usage(self):
        chunks = build_messages_stream_chunks({
            "model": "mock-flash", "messages": [{"role": "user", "content": "hello"}],
        })
        self.assertEqual(chunks[0]["type"], "message_start")
        self.assertEqual(chunks[0]["message"]["usage"], {"input_tokens": 20, "output_tokens": 0})
        self.assertEqual(chunks[1]["type"], "content_block_start")
        self.assertEqual(chunks[2]["delta"]["text"], "def merge_sorted_lists(a, b):\n    return sorted(a + b)")
        self.assertEqual(chunks[-2]["type"], "message_delta")
        self.assertEqual(chunks[-2]["usage"]["output_tokens"], 8)
        self.assertEqual(chunks[-1]["type"], "message_stop")

    def test_stream_tool_use_has_matching_id(self):
        chunks = build_messages_stream_chunks({
            "model": "mock-step-5", "messages": [{"role": "user", "content": "lookup"}],
            "tools": [TOOL], "tool_choice": {"type": "auto"},
        })
        start = next(chunk for chunk in chunks if chunk["type"] == "content_block_start")
        delta = next(chunk for chunk in chunks if chunk["type"] == "content_block_delta")
        self.assertEqual(start["content_block"]["type"], "tool_use")
        self.assertEqual(start["content_block"]["id"], "call_mock_1")
        self.assertEqual(json.loads(delta["delta"]["partial_json"]), {"term": "mock"})
        self.assertEqual(chunks[-2]["delta"]["stop_reason"], "tool_use")


class MessagesLoopbackTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.record = Path(self.tmp.name) / "requests.jsonl"
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), MockStepPlanHandler)
        self.server.record_path = self.record
        self.thread = threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.tmp.cleanup()

    def post(self, path: str, body: dict, api_key: str = "validation-only"):
        request = Request(
            f"http://127.0.0.1:{self.server.server_port}{path}",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "x-api-key": api_key},
            method="POST",
        )
        return urlopen(request, timeout=5)

    def test_messages_path_records_api_key_without_logging_its_value(self):
        with self.post("/step_plan/v1/messages", {
            "model": "mock-step-5", "max_tokens": 64,
            "messages": [{"role": "user", "content": "hello"}],
        }) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(json.load(response)["type"], "message")
        record = json.loads(self.record.read_text(encoding="utf-8"))
        self.assertEqual(record["path"], "/step_plan/v1/messages")
        self.assertTrue(record["x_api_key_present"])
        self.assertEqual(record["x_api_key_sha256"], authorization_fingerprint("validation-only"))
        self.assertFalse(record["authorization_present"])
        self.assertNotIn("validation-only", self.record.read_text(encoding="utf-8"))

    def test_old_step_plan_path_is_rejected(self):
        with self.assertRaises(HTTPError) as raised:
            self.post("/step_plan/messages", {
                "model": "mock-step-5", "messages": [{"role": "user", "content": "hello"}],
            })
        self.assertEqual(raised.exception.code, 404)

    def test_models_endpoint_lists_router_aliases(self):
        with urlopen(f"http://127.0.0.1:{self.server.server_port}/v1/models", timeout=5) as response:
            self.assertEqual(response.status, 200)
            payload = json.load(response)
        names = {item["id"] for item in payload["data"]}
        self.assertTrue({"step-router", "step-5-explicit", "step-3.7-flash-explicit"}.issubset(names))
        self.assertFalse(self.record.exists())

    def test_direct_messages_path_is_supported_for_step_code_launcher_checks(self):
        body = {
            "model": "step-router", "max_tokens": 64, "stream": True,
            "messages": [{"role": "user", "content": "PHASE_B_DIRECT_MARKER"}],
        }
        with self.post("/v1/messages", body, api_key="step-router-local") as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers["Content-Type"], "text/event-stream")
            raw = response.read().decode("utf-8")
        events = [json.loads(line[5:].strip()) for line in raw.splitlines() if line.startswith("data:")]
        self.assertEqual(events[0]["type"], "message_start")
        self.assertEqual(events[-1]["type"], "message_stop")
        record = json.loads(self.record.read_text(encoding="utf-8"))
        self.assertEqual(record["path"], "/v1/messages")
        self.assertEqual(record["model"], "step-router")
        self.assertTrue(record["x_api_key_present"])
        self.assertNotIn("step-router-local", self.record.read_text(encoding="utf-8"))

    def test_simulated_router_upstream_records_response_model_separately(self):
        self.server.simulate_router_upstream = True
        body = {
            "model": "step-router", "max_tokens": 64, "stream": True,
            "messages": [{"role": "user", "content": "translate [MOCK_ROUTE_FLASH]"}],
        }
        with self.post("/v1/messages", body, api_key="validation-only") as response:
            raw = response.read().decode("utf-8")
        self.assertIn('"model": "mock-flash"', raw)
        record = json.loads(self.record.read_text(encoding="utf-8"))
        self.assertEqual(record["model"], "step-router")
        self.assertEqual(record["response_model"], "mock-flash")

    def test_messages_sse_and_tool_error_are_preserved(self):
        body = {
            "model": "mock-step-5", "max_tokens": 64, "stream": True,
            "messages": [tool_result(True)], "tools": [TOOL],
        }
        with self.post("/step_plan/v1/messages", body) as response:
            self.assertEqual(response.headers["Content-Type"], "text/event-stream")
            raw = response.read().decode("utf-8")
        events = [json.loads(line[5:].strip()) for line in raw.splitlines() if line.startswith("data:")]
        self.assertEqual(events[-1]["type"], "message_stop")
        record = json.loads(self.record.read_text(encoding="utf-8"))
        result = record["messages"][0]["content"][0]
        self.assertEqual(result["type"], "tool_result")
        self.assertIs(result["is_error"], True)
        self.assertEqual(result["tool_use_id"], "call_mock_1")


if __name__ == "__main__":
    unittest.main()
