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
    build_mock_response,
    build_mock_stream_chunks,
    simulated_response_model,
)


TOOL = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Look up a term",
        "parameters": {"type": "object", "properties": {"term": {"type": "string"}}},
    },
}

READ = {
    "type": "function",
    "function": {
        "name": "read",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}


class MockStepPlanTests(unittest.TestCase):
    def test_authorization_fingerprint_is_stable_and_does_not_expose_value(self):
        self.assertEqual(authorization_fingerprint("Bearer validation-only"), authorization_fingerprint("Bearer validation-only"))
        self.assertNotEqual(authorization_fingerprint("Bearer validation-only"), authorization_fingerprint("Bearer other"))
        self.assertNotIn("validation-only", authorization_fingerprint("Bearer validation-only"))

    def test_text_response_has_cache_and_reasoning_usage(self):
        response = build_mock_response({"model": "mock-flash", "messages": [{"role": "user", "content": "hello"}]})
        self.assertEqual(response["model"], "mock-flash")
        self.assertEqual(response["choices"][0]["message"]["content"], "def merge_sorted_lists(a, b):\n    return sorted(a + b)")
        self.assertEqual(response["choices"][0]["finish_reason"], "stop")
        self.assertEqual(response["usage"]["prompt_tokens_details"]["cached_tokens"], 12)
        self.assertEqual(response["usage"]["completion_tokens_details"]["reasoning_tokens"], 3)

    def test_text_response_includes_created_timestamp(self):
        response = build_mock_response({"model": "mock-flash", "messages": [{"role": "user", "content": "hello"}]})
        self.assertIsInstance(response.get("created"), int)
        self.assertGreater(response["created"], 0)

    def test_text_response_preserves_existing_verify_marker(self):
        response = build_mock_response({"model": "mock-flash", "messages": [{"role": "user", "content": "hello"}]})
        self.assertIn("def merge_sorted_lists", response["choices"][0]["message"]["content"])

    def test_tool_call_response_preserves_finish_reason(self):
        response = build_mock_response({
            "model": "mock-step-5",
            "messages": [{"role": "user", "content": "lookup this"}],
            "tools": [TOOL],
            "tool_choice": "auto",
        })
        choice = response["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertIsNone(choice["message"]["content"])
        self.assertEqual(choice["message"]["tool_calls"][0]["id"], "call_mock_1")
        self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"], "lookup")

    def test_tool_choice_none_returns_text_instead_of_tool_call(self):
        response = build_mock_response({
            "model": "mock-step-5",
            "messages": [{"role": "user", "content": "lookup this"}],
            "tools": [TOOL],
            "tool_choice": "none",
        })
        choice = response["choices"][0]
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertNotIn("tool_calls", choice["message"])
        self.assertIsInstance(choice["message"]["content"], str)
        self.assertTrue(choice["message"]["content"].strip())

    def test_tools_without_tool_choice_return_text_unless_marked(self):
        plain = build_mock_response({
            "model": "step-router",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [TOOL],
        })
        self.assertEqual(plain["choices"][0]["finish_reason"], "tool_calls")
        from scripts.mock_step_plan import build_messages_response
        text = build_messages_response({
            "model": "step-router",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [TOOL],
        })
        self.assertEqual(text["stop_reason"], "end_turn")
        marked = build_messages_response({
            "model": "step-router",
            "messages": [{"role": "user", "content": "[MOCK_TOOL] lookup this"}],
            "tools": [TOOL],
        })
        self.assertEqual(marked["stop_reason"], "tool_use")
        self.assertEqual(marked["content"][0]["id"], "call_mock_1")
        forced_text = build_messages_response({
            "model": "step-router",
            "messages": [{"role": "user", "content": "hello [MOCK_TEXT]"}],
            "tools": [TOOL],
            "tool_choice": {"type": "auto"},
        })
        self.assertEqual(forced_text["stop_reason"], "end_turn")
        self.assertEqual(forced_text["content"][0]["type"], "text")

    def test_messages_read_ok_marker_returns_read_tool_use(self):
        response = build_messages_response({
            "model": "step-router",
            "messages": [{"role": "user", "content": "[MOCK_READ_OK] read note.txt"}],
            "tools": [READ],
        })
        self.assertEqual(response["stop_reason"], "tool_use")
        self.assertEqual(response["content"], [{
            "type": "tool_use", "id": "call_mock_1", "name": "read", "input": {"path": "note.txt"},
        }])

    def test_messages_read_ok_sse_preserves_read_input(self):
        events = build_messages_stream_chunks({
            "model": "step-router",
            "messages": [{"role": "user", "content": "[MOCK_READ_OK] read note.txt"}],
            "tools": [READ],
        })
        block_start = next(event for event in events if event["type"] == "content_block_start")
        input_delta = next(event for event in events if event["type"] == "content_block_delta")
        message_delta = next(event for event in events if event["type"] == "message_delta")
        self.assertEqual(block_start["content_block"]["type"], "tool_use")
        self.assertEqual(block_start["content_block"]["name"], "read")
        self.assertEqual(json.loads(input_delta["delta"]["partial_json"]), {"path": "note.txt"})
        self.assertEqual(message_delta["delta"]["stop_reason"], "tool_use")
        self.assertEqual(events[-1]["type"], "message_stop")

    def test_mock_tool_marker_keeps_term_tool_semantics(self):
        response = build_messages_response({
            "model": "step-router",
            "messages": [{"role": "user", "content": "[MOCK_TOOL] lookup this"}],
            "tools": [TOOL],
        })
        self.assertEqual(response["stop_reason"], "tool_use")
        self.assertEqual(response["content"][0]["name"], "lookup")
        self.assertEqual(response["content"][0]["input"], {"term": "mock"})

    def test_tool_result_gets_final_content(self):
        response = build_mock_response({
            "model": "mock-step-5",
            "messages": [
                {"role": "user", "content": "lookup this"},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "call_mock_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "call_mock_1", "content": "found"},
            ],
            "tools": [TOOL],
        })
        choice = response["choices"][0]
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(choice["message"]["content"], "mock tool result received")

    def test_stream_includes_reasoning_aliases_and_terminal_usage(self):
        chunks = build_mock_stream_chunks({
            "model": "mock-flash",
            "messages": [{"role": "user", "content": "hello"}],
            "stream_options": {"include_usage": True},
        })
        reasoning = next(chunk for chunk in chunks if chunk.get("choices") and chunk["choices"][0].get("delta", {}).get("reasoning_content"))
        self.assertEqual(reasoning["choices"][0]["delta"]["reasoning"], "mock reasoning")
        self.assertEqual(reasoning["choices"][0]["delta"]["reasoning_content"], "mock reasoning")
        terminal = chunks[-1]
        self.assertEqual(terminal["choices"], [])
        self.assertEqual(terminal["usage"]["prompt_tokens_details"]["cached_tokens"], 12)
        self.assertEqual(terminal["usage"]["completion_tokens_details"]["reasoning_tokens"], 3)

    def test_stream_chunks_include_protocol_fields(self):
        bodies = [
            {"model": "mock-flash", "messages": [{"role": "user", "content": "hello"}]},
            {"model": "mock-step-5", "messages": [{"role": "user", "content": "lookup"}], "tools": [TOOL]},
            {"model": "mock-flash", "messages": [{"role": "user", "content": "[MOCK_ERROR]"}]},
        ]
        for body in bodies:
            with self.subTest(body=body):
                for chunk in build_mock_stream_chunks(body):
                    self.assertEqual(chunk.get("id"), "chatcmpl-step-router-mock")
                    self.assertEqual(chunk.get("object"), "chat.completion.chunk")
                    self.assertIsInstance(chunk.get("created"), int)
                    self.assertGreater(chunk["created"], 0)
                    for choice in chunk.get("choices") or []:
                        self.assertEqual(choice.get("index"), 0)

    def test_stream_usage_requires_include_usage(self):
        base = {"model": "mock-flash", "messages": [{"role": "user", "content": "hello"}]}
        for stream_options in (None, {}, {"include_usage": False}):
            with self.subTest(stream_options=stream_options):
                body = dict(base)
                if stream_options is not None:
                    body["stream_options"] = stream_options
                chunks = build_mock_stream_chunks(body)
                self.assertFalse(any(chunk.get("usage") for chunk in chunks))
        chunks = build_mock_stream_chunks({**base, "stream_options": {"include_usage": True}})
        self.assertEqual(chunks[-1]["choices"], [])
        self.assertEqual(chunks[-1]["usage"]["total_tokens"], 28)

    def test_stream_tool_call_chunks(self):
        chunks = build_mock_stream_chunks({
            "model": "mock-step-5",
            "messages": [{"role": "user", "content": "lookup this"}],
            "tools": [TOOL],
            "stream_options": {"include_usage": True},
        })
        tool_delta = next(chunk for chunk in chunks if chunk.get("choices") and chunk["choices"][0].get("delta", {}).get("tool_calls"))
        self.assertEqual(tool_delta["choices"][0]["delta"]["tool_calls"][0]["id"], "call_mock_1")
        self.assertTrue(any(chunk.get("choices") and chunk["choices"][0].get("finish_reason") == "tool_calls" for chunk in chunks))

    def test_stream_tool_choice_none_has_no_tool_calls(self):
        chunks = build_mock_stream_chunks({
            "model": "mock-step-5",
            "messages": [{"role": "user", "content": "lookup this"}],
            "tools": [TOOL],
            "tool_choice": "none",
            "stream_options": {"include_usage": True},
        })
        deltas = [choice.get("delta", {}) for chunk in chunks for choice in chunk.get("choices") or []]
        self.assertFalse(any(delta.get("tool_calls") for delta in deltas))
        self.assertTrue(any(chunk.get("choices") and chunk["choices"][0].get("finish_reason") == "stop" for chunk in chunks))
        content = "".join(delta.get("content", "") for delta in deltas)
        self.assertTrue(content.strip())

    def test_stream_error_event_is_explicit(self):
        chunks = build_mock_stream_chunks({"model": "mock-flash", "messages": [{"role": "user", "content": "[MOCK_ERROR]"}]})
        self.assertTrue(any(chunk.get("error", {}).get("type") == "server_error" for chunk in chunks))
        self.assertTrue(any(chunk.get("choices") and chunk["choices"][0].get("delta", {}).get("content") == "partial" for chunk in chunks))

    def test_simulated_router_response_model_mapping(self):
        self.assertEqual(
            simulated_response_model({"model": "step-router", "messages": [{"role": "user", "content": "hi"}]}),
            "mock-step-5",
        )
        self.assertEqual(
            simulated_response_model({"model": "step-router", "messages": [{"role": "user", "content": "[MOCK_ROUTE_FLASH]"}]}),
            "mock-flash",
        )
        self.assertEqual(simulated_response_model({"model": "step-5-explicit", "messages": []}), "mock-step-5")
        self.assertEqual(simulated_response_model({"model": "step-3.7-flash-explicit", "messages": []}), "mock-flash")
        self.assertIsNone(simulated_response_model({"model": "other", "messages": []}))

    def test_response_model_override_does_not_change_request_model(self):
        body = {"model": "step-router", "messages": [{"role": "user", "content": "hi"}]}
        response = build_messages_response(body, "mock-step-5")
        self.assertEqual(response["model"], "mock-step-5")
        self.assertEqual(body["model"], "step-router")
        openai = build_mock_response({"model": "step-router", "messages": [{"role": "user", "content": "hi"}]}, "mock-flash")
        self.assertEqual(openai["model"], "mock-flash")


class MockRequestLimitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.record = Path(self.tmp.name) / "requests.jsonl"
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), MockStepPlanHandler)
        self.server.record_path = self.record
        self.server.max_requests = 1
        self.thread = threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.tmp.cleanup()

    def post(self):
        request = Request(
            f"http://127.0.0.1:{self.server.server_port}/v1/messages",
            data=json.dumps({"model": "step-router", "messages": [{"role": "user", "content": "hi"}]}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return urlopen(request, timeout=5)

    def test_post_limit_is_hard_and_rejections_are_counted_separately(self):
        with self.post() as response:
            self.assertEqual(response.status, 200)
            response.read()
        with self.assertRaises(HTTPError) as raised:
            self.post()
        self.assertEqual(raised.exception.code, 429)
        self.assertEqual(len(self.record.read_text(encoding="utf-8").splitlines()), 1)
        try:
            with urlopen(f"http://127.0.0.1:{self.server.server_port}/stats", timeout=5) as response:
                stats = json.load(response)
        except HTTPError as exc:
            self.fail(f"limit stats endpoint returned {exc.code}")
        self.assertEqual(stats["enforcement"], "hard")
        self.assertEqual(stats["hard_limit"], 1)
        self.assertEqual(stats["accepted_requests"], 1)
        self.assertEqual(stats["rejected_requests"], 1)


if __name__ == "__main__":
    unittest.main()
