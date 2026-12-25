from __future__ import annotations

import unittest

from scripts.mock_step_plan import authorization_fingerprint, build_mock_response, build_mock_stream_chunks


TOOL = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Look up a term",
        "parameters": {"type": "object", "properties": {"term": {"type": "string"}}},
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


if __name__ == "__main__":
    unittest.main()
