from __future__ import annotations

import json
import socket
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from scripts.mock_step_plan import (
    MAX_REJECTED_BODY_BYTES,
    MAX_REQUEST_BODY_BYTES,
    MockStepPlanHandler,
    RequestLimiter,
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

READ_FILE = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file",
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
        self.assertEqual(
            json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]),
            {"term": "mock"},
        )

    def test_openai_json_tool_call_uses_declared_read_file_input(self):
        response = build_mock_response({
            "model": "mock-flash",
            "messages": [{"role": "user", "content": "Read README.md and list the installation steps."}],
            "tools": [READ_FILE],
        })
        call = response["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(call["function"]["name"], "read_file")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"path": "mock/note.txt"})

    def test_openai_sse_tool_call_uses_declared_read_file_input(self):
        chunks = build_mock_stream_chunks({
            "model": "mock-flash",
            "messages": [{"role": "user", "content": "Read README.md and list the installation steps."}],
            "tools": [READ_FILE],
            "stream_options": {"include_usage": True},
        })
        tool_delta = next(
            chunk for chunk in chunks
            if chunk.get("choices") and chunk["choices"][0].get("delta", {}).get("tool_calls")
        )
        function = tool_delta["choices"][0]["delta"]["tool_calls"][0]["function"]
        self.assertEqual(function["name"], "read_file")
        self.assertEqual(json.loads(function["arguments"]), {"path": "mock/note.txt"})

    def test_openai_read_tool_input_semantics_unchanged(self):
        response = build_mock_response({
            "model": "mock-step-5",
            "messages": [{"role": "user", "content": "[MOCK_READ_OK] read note.txt"}],
            "tools": [READ],
        })
        call = response["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(call["function"]["name"], "read")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"path": "note.txt"})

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

    def test_messages_read_file_tool_uses_declared_path_input(self):
        read_file = {
            "name": "read_file", "description": "Read a file",
            "input_schema": {
                "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"],
            },
        }
        response = build_messages_response({
            "model": "step-router",
            "messages": [{"role": "user", "content": "explain the short function"}],
            "tools": [read_file],
            "tool_choice": {"type": "auto"},
        })
        self.assertEqual(response["stop_reason"], "tool_use")
        self.assertEqual(response["content"], [{
            "type": "tool_use", "id": "call_mock_1", "name": "read_file",
            "input": {"path": "mock/note.txt"},
        }])

    def test_messages_read_file_sse_preserves_contract_input(self):
        read_file = {
            "name": "read_file", "description": "Read a file",
            "input_schema": {
                "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"],
            },
        }
        events = build_messages_stream_chunks({
            "model": "step-router",
            "messages": [{"role": "user", "content": "explain the short function"}],
            "tools": [read_file],
            "tool_choice": {"type": "auto"},
        })
        block_start = next(event for event in events if event["type"] == "content_block_start")
        input_delta = next(event for event in events if event["type"] == "content_block_delta")
        message_delta = next(event for event in events if event["type"] == "message_delta")
        self.assertEqual(block_start["content_block"]["type"], "tool_use")
        self.assertEqual(block_start["content_block"]["name"], "read_file")
        self.assertEqual(json.loads(input_delta["delta"]["partial_json"]), {"path": "mock/note.txt"})
        self.assertEqual(message_delta["delta"]["stop_reason"], "tool_use")
        self.assertEqual(events[-1]["type"], "message_stop")

    def test_messages_lookup_contract_unchanged(self):
        response = build_messages_response({
            "model": "step-router",
            "messages": [{"role": "user", "content": "lookup this"}],
            "tools": [TOOL],
            "tool_choice": "auto",
        })
        self.assertEqual(response["stop_reason"], "tool_use")
        self.assertEqual(response["content"][0]["name"], "lookup")
        self.assertEqual(response["content"][0]["input"], {"term": "mock"})

    def test_messages_tool_choice_contract_matrix(self):
        read_file = {
            "name": "read_file", "description": "Read a file",
            "input_schema": {
                "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"],
            },
        }
        cases = [
            ("absent", {}, "end_turn"),
            ("auto_string", {"tool_choice": "auto"}, "tool_use"),
            ("auto_dict", {"tool_choice": {"type": "auto"}}, "tool_use"),
            ("none_string", {"tool_choice": "none"}, "end_turn"),
            ("none_dict", {"tool_choice": {"type": "none"}}, "end_turn"),
            (
                "mock_text",
                {"tool_choice": {"type": "auto"}, "messages": [{"role": "user", "content": "hello [MOCK_TEXT]"}]},
                "end_turn",
            ),
            (
                "mock_tool_marker",
                {"messages": [{"role": "user", "content": "hello [MOCK_TOOL]"}]},
                "tool_use",
            ),
        ]
        for name, overrides, expected_stop in cases:
            with self.subTest(name=name):
                body = {
                    "model": "step-router",
                    "messages": [{"role": "user", "content": "hello"}],
                    "tools": [read_file],
                }
                body.update(overrides)
                response = build_messages_response(body)
                self.assertEqual(response["stop_reason"], expected_stop)
                if expected_stop == "tool_use":
                    self.assertEqual(response["content"][0]["input"], {"path": "mock/note.txt"})

    def test_messages_tool_result_history_never_triggers_tool_use(self):
        read_file = {
            "name": "read_file", "description": "Read a file",
            "input_schema": {
                "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"],
            },
        }
        response = build_messages_response({
            "model": "step-router",
            "messages": [
                {"role": "user", "content": "read the note"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "call_mock_1", "name": "read_file", "input": {"path": "mock/note.txt"}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "call_mock_1", "content": "note"},
                ]},
            ],
            "tools": [read_file],
            "tool_choice": {"type": "auto"},
        })
        self.assertEqual(response["stop_reason"], "end_turn")
        self.assertEqual(response["content"], [{"type": "text", "text": "mock tool result received"}])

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
        self.server.request_limiter = RequestLimiter(1)
        self.thread = threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.tmp.cleanup()

    @contextmanager
    def local_server(self, max_requests: int, *, lazy: bool = False):
        record = Path(self.tmp.name) / f"requests-{time.monotonic_ns()}.jsonl"
        server = ThreadingHTTPServer(("127.0.0.1", 0), MockStepPlanHandler)
        server.record_path = record
        server.max_requests = max_requests
        if not lazy:
            server.request_limiter = RequestLimiter(max_requests)
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            yield server, record, thread
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def post(self, server: ThreadingHTTPServer | None = None, body: dict | None = None, timeout: float = 5):
        server = server or self.server
        request = Request(
            f"http://127.0.0.1:{server.server_port}/v1/messages",
            data=json.dumps(body or {"model": "step-router", "messages": [{"role": "user", "content": "hi"}]}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return urlopen(request, timeout=timeout)

    def stats(self, server: ThreadingHTTPServer | None = None) -> dict:
        server = server or self.server
        with urlopen(f"http://127.0.0.1:{server.server_port}/stats", timeout=5) as response:
            return json.load(response)

    def raw_exchange(self, server: ThreadingHTTPServer, request_bytes: bytes, read_timeout: float = 5) -> bytes:
        with socket.create_connection(("127.0.0.1", server.server_port), timeout=5) as sock:
            sock.settimeout(read_timeout)
            sock.sendall(request_bytes)
            data = b""
            while b"\r\n\r\n" not in data:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                data += chunk
            head, _, body = data.partition(b"\r\n\r\n")
            length = 0
            for line in head.split(b"\r\n")[1:]:
                if line.lower().startswith(b"content-length:"):
                    length = int(line.split(b":", 1)[1].strip())
            while len(body) < length:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                body += chunk
            return head + b"\r\n\r\n" + body

    def status_code(self, response: bytes) -> int:
        first_line = response.split(b"\r\n", 1)[0]
        return int(first_line.split()[1])

    def test_post_limit_is_hard_and_rejections_are_counted_separately(self):
        with self.post() as response:
            self.assertEqual(response.status, 200)
            response.read()
        with self.assertRaises(HTTPError) as raised:
            self.post()
        self.assertEqual(raised.exception.code, 429)
        error = json.loads(raised.exception.read())
        raised.exception.close()
        self.assertEqual(error, {"error": {
            "type": "rate_limit_error", "message": "mock POST request limit exceeded",
        }})
        self.assertEqual(len(self.record.read_text(encoding="utf-8").splitlines()), 1)
        stats = self.stats()
        self.assertEqual(stats["enforcement"], "hard")
        self.assertEqual(stats["hard_limit"], 1)
        self.assertEqual(stats["accepted_requests"], 1)
        self.assertEqual(stats["rejected_requests"], 1)

    def test_multiple_rejections_keep_stats_and_log_consistent(self):
        with self.post() as response:
            response.read()
        for _ in range(3):
            with self.assertRaises(HTTPError) as raised:
                self.post()
            self.assertEqual(raised.exception.code, 429)
            payload = json.loads(raised.exception.read())
            raised.exception.close()
            self.assertEqual(payload["error"]["type"], "rate_limit_error")
        stats = self.stats()
        self.assertEqual(stats["accepted_requests"], 1)
        self.assertEqual(stats["rejected_requests"], 3)
        self.assertEqual(len(self.record.read_text(encoding="utf-8").splitlines()), 1)

    def test_large_bounded_rejected_body_returns_429_and_is_not_logged(self):
        large_body = {"model": "step-router", "messages": [{"role": "user", "content": "x" * 200_000}]}
        with self.post() as response:
            response.read()
        with self.assertRaises(HTTPError) as raised:
            self.post(body=large_body)
        self.assertEqual(raised.exception.code, 429)
        payload = json.loads(raised.exception.read())
        raised.exception.close()
        self.assertEqual(payload["error"]["type"], "rate_limit_error")
        stats = self.stats()
        self.assertEqual(stats["accepted_requests"], 1)
        self.assertEqual(stats["rejected_requests"], 1)
        lines = self.record.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 1)
        self.assertNotIn("xxxx", lines[0])

    def test_health_and_stats_do_not_consume_post_budget(self):
        with urlopen(f"http://127.0.0.1:{self.server.server_port}/health", timeout=5) as response:
            self.assertEqual(response.status, 200)
            response.read()
        for _ in range(2):
            stats = self.stats()
            self.assertEqual(stats["accepted_requests"], 0)
            self.assertEqual(stats["rejected_requests"], 0)
        with self.post() as response:
            response.read()
        stats = self.stats()
        self.assertEqual(stats["accepted_requests"], 1)
        self.assertEqual(stats["rejected_requests"], 0)
        with self.assertRaises(HTTPError) as raised:
            self.post()
        raised.exception.read()
        raised.exception.close()
        self.assertEqual(self.stats()["rejected_requests"], 1)

    def test_concurrent_requests_cannot_exceed_hard_limit_with_lazy_limiter(self):
        with self.local_server(1, lazy=True) as (server, record, _thread):
            def call(_index):
                try:
                    with self.post(server) as response:
                        response.read()
                        return response.status
                except HTTPError as exc:
                    exc.read()
                    exc.close()
                    return exc.code

            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(call, range(8)))
            self.assertEqual(results.count(200), 1, results)
            self.assertEqual(results.count(429), 7, results)
            stats = self.stats(server)
            self.assertEqual(stats["accepted_requests"], 1)
            self.assertEqual(stats["rejected_requests"], 7)
            self.assertEqual(len(record.read_text(encoding="utf-8").splitlines()), 1)

    def test_invalid_content_length_is_rejected_without_blocking(self):
        with self.local_server(10) as (server, record, _thread):
            for value in (b"abc", b"-1", b"1.5"):
                with self.subTest(value=value):
                    response = self.raw_exchange(
                        server,
                        b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                        b"Content-Type: application/json\r\nContent-Length: " + value + b"\r\n"
                        b"Connection: close\r\n\r\n",
                    )
                    self.assertEqual(self.status_code(response), 400, response[:120])
                    self.assertIn(b"invalid_request_error", response)
            with urlopen(f"http://127.0.0.1:{server.server_port}/health", timeout=5) as response:
                self.assertEqual(response.status, 200)
            self.assertFalse(record.exists() and record.read_text(encoding="utf-8").strip())

    def test_oversized_accepted_body_is_rejected_boundedly(self):
        with self.local_server(5) as (server, record, _thread):
            response = self.raw_exchange(
                server,
                b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\nContent-Length: "
                + str(MAX_REQUEST_BODY_BYTES + 1).encode() + b"\r\nConnection: close\r\n\r\n",
            )
            self.assertEqual(self.status_code(response), 400, response[:120])
            self.assertIn(b"invalid_request_error", response)
            self.assertIn(b"connection: close", response.lower())
            with urlopen(f"http://127.0.0.1:{server.server_port}/health", timeout=5) as health:
                self.assertEqual(health.status, 200)
            self.assertFalse(record.exists())

    def test_oversized_rejected_body_is_closed_boundedly(self):
        with self.local_server(1) as (server, record, _thread):
            with self.post(server) as response:
                response.read()
            response = self.raw_exchange(
                server,
                b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\nContent-Length: "
                + str(MAX_REJECTED_BODY_BYTES + 1).encode() + b"\r\nConnection: close\r\n\r\n",
            )
            self.assertEqual(self.status_code(response), 429, response[:120])
            self.assertIn(b"rate_limit_error", response)
            self.assertIn(b"connection: close", response.lower())
            stats = self.stats(server)
            self.assertEqual(stats["accepted_requests"], 1)
            self.assertEqual(stats["rejected_requests"], 1)
            self.assertEqual(len(record.read_text(encoding="utf-8").splitlines()), 1)

    def test_incomplete_rejected_body_finishes_boundedly(self):
        with self.local_server(1) as (server, record, _thread):
            with self.post(server) as response:
                response.read()
            started = time.monotonic()
            with socket.create_connection(("127.0.0.1", server.server_port), timeout=5) as sock:
                sock.settimeout(6)
                sock.sendall(
                    b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    b"Content-Type: application/json\r\nContent-Length: 100\r\n"
                    b"Connection: close\r\n\r\n" + b"x" * 10,
                )
                data = b""
                while b"\r\n\r\n" not in data:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    data += chunk
            elapsed = time.monotonic() - started
            self.assertLess(elapsed, 4.0)
            self.assertEqual(self.status_code(data), 429, data[:120])
            self.assertEqual(self.stats(server)["rejected_requests"], 1)
            self.assertEqual(len(record.read_text(encoding="utf-8").splitlines()), 1)

    def test_server_shutdown_releases_thread_and_socket(self):
        with self.local_server(1) as (server, record, thread):
            with self.post(server) as response:
                response.read()
            with self.assertRaises(HTTPError) as raised:
                self.post(server)
            raised.exception.read()
            raised.exception.close()
            self.assertEqual(len(record.read_text(encoding="utf-8").splitlines()), 1)
        self.assertFalse(thread.is_alive())
        self.assertEqual(server.socket.fileno(), -1)


if __name__ == "__main__":
    unittest.main()
