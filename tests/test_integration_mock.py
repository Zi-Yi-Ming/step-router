from __future__ import annotations

import copy
import io
import json
import subprocess
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, call, patch

from scripts import integration_mock
from scripts.mock_step_plan import authorization_fingerprint


USAGE = {
    "prompt_tokens": 20,
    "completion_tokens": 8,
    "total_tokens": 28,
    "prompt_tokens_details": {"cached_tokens": 12},
    "completion_tokens_details": {"reasoning_tokens": 3},
}
CASE = {
    "case_id": "test-case",
    "messages": [{"role": "user", "content": "hello"}],
    "requested_model": "step-router",
    "expected_logical_model": "step5",
    "expected_provider_model": "mock-step-5",
    "expected_decision": "step5-default",
}
TOOLS = [{
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Look up a term",
        "parameters": {"type": "object", "properties": {"term": {"type": "string"}}, "required": ["term"]},
    },
}]


def completion(model: str = "mock-step-5", message: dict | None = None, finish_reason: str = "stop") -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [{
            "index": 0,
            "message": message if message is not None else {"role": "assistant", "content": "ok"},
            "finish_reason": finish_reason,
        }],
        "usage": copy.deepcopy(USAGE),
    }


def sse_raw(model: str = "mock-step-5") -> str:
    chunks = [
        {"id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 1, "model": model, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
        {"id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 1, "model": model, "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}]},
        {"id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 1, "model": model, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 1, "model": model, "choices": [], "usage": USAGE},
    ]
    return sse_raw_from_chunks(chunks)


def sse_raw_from_chunks(chunks: list[dict]) -> str:
    return "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks) + "data: [DONE]\n\n"


def messages_text_events(text: str = "ok") -> list[dict]:
    return [
        {"type": "message_start", "message": {"model": "mock-flash", "usage": {"input_tokens": 20, "output_tokens": 0}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 8}},
        {"type": "message_stop"},
    ]


def messages_sse(events: list[dict]) -> str:
    return "".join("event: " + event["type"] + "\ndata: " + json.dumps(event) + "\n\n" for event in events)


def response_headers(decision: str = "step5-default") -> dict[str, str]:
    return {
        "content-type": "application/json",
        "x-vsr-selected-model": "step5",
        "x-vsr-selected-decision": decision,
        "x-vsr-response-path": "upstream",
    }


def mock_record(body: dict, model: str = "mock-step-5") -> dict:
    record_body = copy.deepcopy(body)
    record_body["model"] = model
    return {
        "path": "/step_plan/v1/chat/completions",
        "model": model,
        "authorization_present": True,
        "authorization_sha256": authorization_fingerprint("Bearer validation-only"),
        "reasoning_effort": body.get("reasoning_effort"),
        "tools": body.get("tools"),
        "tool_choice": body.get("tool_choice"),
        "messages": body.get("messages"),
        "body": record_body,
    }


def request_body(stream: bool = False) -> dict:
    body = {"model": "step-router", "messages": copy.deepcopy(CASE["messages"]), "max_tokens": 64, "temperature": 0}
    if stream:
        body.update({"stream": True, "stream_options": {"include_usage": True}})
    return body


class IntegrationResponseTests(unittest.TestCase):
    def assert_run_case_rejected(self, raw: str, pattern: str, stream: bool = False) -> None:
        body = request_body(stream=stream)
        headers = {**response_headers(), "content-type": "text/event-stream" if stream else "application/json"}
        with patch.object(integration_mock, "post_chat", return_value=(200, headers, raw)), patch.object(
            integration_mock, "read_records", side_effect=[[], [mock_record(body)]]
        ):
            with self.assertRaisesRegex(AssertionError, pattern):
                integration_mock.run_case(1, CASE, Path("unused"), stream=stream)

    def test_run_case_rejects_json_stop_without_non_empty_content(self):
        for content in (None, "", " \n\t"):
            with self.subTest(content=content):
                raw = json.dumps(completion(message={"role": "assistant", "content": content}))
                self.assert_run_case_rejected(raw, "non-empty content")

    def test_run_case_rejects_sse_stop_without_non_empty_content(self):
        chunks = [
            {"id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 1, "model": "mock-step-5", "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
            {"id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 1, "model": "mock-step-5", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {"id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 1, "model": "mock-step-5", "choices": [], "usage": USAGE},
        ]
        self.assert_run_case_rejected(sse_raw_from_chunks(chunks), "non-empty content", stream=True)

    def test_run_case_rejects_json_error_with_normal_choices(self):
        payload = completion()
        payload["error"] = {"type": "server_error", "message": "explicit error"}
        self.assert_run_case_rejected(json.dumps(payload), "error")

    def test_run_case_rejects_malformed_tool_calls(self):
        valid_call = {
            "id": "call_mock_1",
            "type": "function",
            "function": {"name": "lookup", "arguments": '{"term":"mock"}'},
        }
        invalid_calls = [
            [{}],
            [{**valid_call, "id": ""}],
            [{**valid_call, "type": "custom"}],
            [{**valid_call, "function": {"name": "", "arguments": "{}"}}],
            [{**valid_call, "function": {"name": "lookup", "arguments": "{"}}],
            [valid_call, {}],
        ]
        for tool_calls in invalid_calls:
            with self.subTest(tool_calls=tool_calls):
                payload = completion(
                    message={"role": "assistant", "content": None, "tool_calls": tool_calls},
                    finish_reason="tool_calls",
                )
                self.assert_run_case_rejected(json.dumps(payload), "tool call")

    def test_run_case_rejects_sse_data_after_done(self):
        late_chunk = {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "mock-step-5",
            "choices": [{"index": 0, "delta": {"content": "late"}, "finish_reason": None}],
        }
        raw = sse_raw() + "data: " + json.dumps(late_chunk) + "\n\n"
        self.assert_run_case_rejected(raw, r"after \[DONE\]", stream=True)

    def test_run_case_requires_json_content_type(self):
        body = request_body()
        raw = json.dumps(completion())
        headers = {**response_headers(), "content-type": "text/plain"}
        with patch.object(integration_mock, "post_chat", return_value=(200, headers, raw)), patch.object(
            integration_mock, "read_records", side_effect=[[], [mock_record(body)]]
        ):
            with self.assertRaisesRegex(AssertionError, "Content-Type"):
                integration_mock.run_case(1, CASE, Path("unused"))

    def test_run_case_requires_sse_content_type(self):
        body = request_body(stream=True)
        headers = {**response_headers(), "content-type": "application/json"}
        with patch.object(integration_mock, "post_chat", return_value=(200, headers, sse_raw())), patch.object(
            integration_mock, "read_records", side_effect=[[], [mock_record(body)]]
        ):
            with self.assertRaisesRegex(AssertionError, "Content-Type"):
                integration_mock.run_case(1, CASE, Path("unused"), stream=True)

    def test_stream_case_requires_mock_include_usage(self):
        body = request_body(stream=True)
        body["stream_options"]["include_usage"] = False
        headers = {**response_headers(), "content-type": "text/event-stream"}
        with patch.object(integration_mock, "post_chat", return_value=(200, headers, sse_raw())), patch.object(
            integration_mock, "read_records", side_effect=[[], [mock_record(body)]]
        ):
            with self.assertRaisesRegex(AssertionError, "include_usage"):
                integration_mock.run_case(1, CASE, Path("unused"), stream=True)

    def test_summarize_stream_assembles_fragmented_tool_call(self):
        chunks = [
            {"model": "mock-step-5", "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
            {"model": "mock-step-5", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_", "type": "func", "function": {"name": "look", "arguments": '{"term":'}}]}, "finish_reason": None}]},
            {"model": "mock-step-5", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "mock_1", "type": "tion", "function": {"name": "up", "arguments": '"cache"}'}}]}, "finish_reason": None}]},
            {"model": "mock-step-5", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
            {"model": "mock-step-5", "choices": [], "usage": USAGE},
        ]
        raw = "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        summary = integration_mock.summarize_response(raw, stream=True)
        self.assertEqual(summary["message"], {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_mock_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"term":"cache"}'},
            }],
        })
        self.assertEqual(summary["finish_reason"], "tool_calls")

    def test_summarize_stream_keeps_choice_and_tool_indexes_separate(self):
        chunks = [
            {"model": "mock-step-5", "choices": [{"index": 1, "delta": {"tool_calls": [{"index": 0, "id": "call_b", "type": "function", "function": {"name": "beta", "arguments": "{}"}}]}, "finish_reason": None}]},
            {"model": "mock-step-5", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 1, "id": "call_a2", "type": "function", "function": {"name": "second", "arguments": "{}"}}]}, "finish_reason": None}]},
            {"model": "mock-step-5", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_a1", "type": "function", "function": {"name": "first", "arguments": "{}"}}]}, "finish_reason": None}]},
            {"model": "mock-step-5", "choices": [{"index": 1, "delta": {}, "finish_reason": "tool_calls"}, {"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        ]
        raw = "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        summary = integration_mock.summarize_response(raw, stream=True)
        self.assertEqual([choice["index"] for choice in summary.get("choices", [])], [0, 1])
        self.assertEqual([tool["id"] for tool in summary["choices"][0]["message"]["tool_calls"]], ["call_a1", "call_a2"])
        self.assertEqual([tool["id"] for tool in summary["choices"][1]["message"]["tool_calls"]], ["call_b"])
        self.assertEqual(summary["message"]["tool_calls"][0]["id"], "call_a1")


class IntegrationToolLoopTests(unittest.TestCase):
    def assert_tool_loop_rejected(self, pattern: str, mutate_first=None, mutate_second=None) -> None:
        messages = [{"role": "user", "content": "Look up the cache documentation."}]
        first_message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "call_mock_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"term":"mock"}'},
            }],
        }
        first = completion(message=first_message, finish_reason="tool_calls")
        first_body = {"model": "step-router", "messages": messages, "tools": TOOLS, "tool_choice": "auto", "max_tokens": 64}
        first_record = mock_record(first_body)
        if mutate_first is not None:
            mutate_first(first, first_record)
        second_messages = messages + [first_message, {"role": "tool", "tool_call_id": "call_mock_1", "content": "found"}]
        second_body = {"model": "step-router", "messages": second_messages, "tools": TOOLS, "tool_choice": "auto", "max_tokens": 64}
        second = completion(message={"role": "assistant", "content": "mock tool result received"})
        second_record = mock_record(second_body)
        if mutate_second is not None:
            mutate_second(second, second_record)
        responses = [
            (200, response_headers(), json.dumps(first)),
            (200, response_headers("step5-tool-loop"), json.dumps(second)),
        ]
        with patch.object(integration_mock, "post_chat", side_effect=responses), patch.object(
            integration_mock,
            "read_records",
            side_effect=[[], [first_record], [first_record], [first_record, second_record]],
        ):
            with self.assertRaisesRegex(AssertionError, pattern):
                integration_mock.run_tool_loop(1, Path("unused"))

    def test_rejects_non_assistant_tool_message(self):
        self.assert_tool_loop_rejected(
            "assistant role",
            mutate_first=lambda first, _record: first["choices"][0]["message"].update(role="user"),
        )

    def test_rejects_wrong_tool_call_count(self):
        def mutate(first, _record):
            calls = first["choices"][0]["message"]["tool_calls"]
            calls.append(copy.deepcopy(calls[0]))
        self.assert_tool_loop_rejected("exactly one tool call", mutate_first=mutate)

    def test_rejects_wrong_tool_call_type(self):
        self.assert_tool_loop_rejected(
            "tool call type",
            mutate_first=lambda first, _record: first["choices"][0]["message"]["tool_calls"][0].update(type="custom"),
        )

    def test_rejects_malformed_tool_function(self):
        self.assert_tool_loop_rejected(
            "tool call function",
            mutate_first=lambda first, _record: first["choices"][0]["message"]["tool_calls"][0]["function"].pop("arguments"),
        )

    def test_rejects_non_assistant_final_message(self):
        self.assert_tool_loop_rejected(
            "assistant role",
            mutate_second=lambda second, _record: second["choices"][0]["message"].update(role="user"),
        )

    def test_rejects_second_turn_backend_model_mismatch(self):
        def mutate(_second, record):
            record["model"] = "mock-flash"
            record["body"]["model"] = "mock-flash"
        self.assert_tool_loop_rejected("second turn backend model", mutate_second=mutate)

    def test_rejects_second_turn_path_mismatch(self):
        self.assert_tool_loop_rejected(
            "second turn backend path",
            mutate_second=lambda _second, record: record.update(path="/v1/chat/completions"),
        )

    def test_rejects_second_turn_authorization_mismatch(self):
        self.assert_tool_loop_rejected(
            "second turn Authorization",
            mutate_second=lambda _second, record: record.update(authorization_sha256="wrong"),
        )

    def test_rejects_second_turn_response_model_mismatch(self):
        self.assert_tool_loop_rejected(
            "second turn response model",
            mutate_second=lambda second, _record: second.update(model="mock-flash"),
        )


class IntegrationCleanupTests(unittest.TestCase):
    def test_cleanup_exception_still_terminates_waits_and_kills_mock(self):
        process = Mock()
        process.wait.side_effect = [subprocess.TimeoutExpired(cmd="mock", timeout=10), 0]
        records = [
            mock_record(request_body(), model="mock-step-5"),
            mock_record(request_body(), model="mock-flash"),
        ]

        def render_config(_template, target, _env, profile="openai"):
            target.write_text("debug: false\n", encoding="utf-8")
            return target

        models = {"data": [{"id": model} for model in [
            "step-router", "step-5-explicit", "step-3.7-flash-explicit",
            "step-router-v2", "vllm-sr/auto", "stepthesis/step5", "stepthesis/step37-flash",
        ]]}
        with (
            patch.object(integration_mock.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout="", stderr="")),
            patch.object(integration_mock.subprocess, "Popen", return_value=process),
            patch.object(integration_mock, "free_port", side_effect=[18080, 18081]),
            patch.object(integration_mock, "wait_http"),
            patch.object(integration_mock.router, "render_config", side_effect=render_config),
            patch.object(integration_mock.router, "validate_rendered_backends"),
            patch.object(integration_mock.router, "start_router", return_value=0),
            patch.object(integration_mock.router, "cleanup_owned_container", side_effect=RuntimeError("cleanup failed")),
            patch.object(integration_mock, "urlopen", return_value=io.BytesIO(json.dumps(models).encode())),
            patch.object(integration_mock.verify, "run_verification", return_value={"summary": {"passed": True}}),
            patch.object(integration_mock, "run_case", return_value={"case_id": "mock"}),
            patch.object(integration_mock, "run_tool_loop", return_value={}),
            patch.object(integration_mock, "run_stream_checks", return_value={}),
            patch.object(integration_mock, "read_records", return_value=records),
            patch.object(integration_mock.cache, "run_experiment", return_value={"status": "completed_mock", "attempted": 0}) as run_experiment,
            patch.object(integration_mock, "assert_cache_mock_coverage", return_value={
                "scope": "python_offline_mock",
                "groups": list("ABCDEFG"),
                "requests": 28,
                "status": "completed_mock",
            }),
            redirect_stderr(io.StringIO()) as stderr,
        ):
            result = integration_mock.main()
        self.assertEqual(result, 1)
        self.assertIn("cleanup failed", stderr.getvalue())
        process.terminate.assert_called_once_with()
        self.assertEqual(process.wait.call_args_list, [call(timeout=10), call()])
        process.kill.assert_called_once_with()
        self.assertEqual(run_experiment.call_args.kwargs["groups"], "A,B,C,D,E,F,G")


class MessagesIntegrationTests(unittest.TestCase):
    def assert_stream_rejected(self, events: list[dict], headers: dict | None = None) -> None:
        with self.assertRaises(AssertionError):
            integration_mock.assert_messages_text_stream(
                messages_sse(events), "mock-flash", "test", headers or {"content-type": "text/event-stream"},
            )

    def test_messages_sse_requires_complete_text_lifecycle(self):
        complete = messages_text_events()
        cases = {
            "missing_start": complete[1:],
            "missing_block_start": complete[:1] + complete[2:],
            "missing_delta": complete[:2] + complete[3:],
            "unclosed_block": complete[:3] + complete[4:],
            "missing_message_delta": complete[:4] + complete[5:],
            "missing_stop": complete[:-1],
            "empty_text": messages_text_events(""),
            "wrong_order": complete[:2] + [complete[3], complete[2]] + complete[4:],
        }
        for name, events in cases.items():
            with self.subTest(name=name):
                self.assert_stream_rejected(events)

    def test_messages_sse_rejects_error_event(self):
        events = messages_text_events()
        events.insert(2, {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})
        self.assert_stream_rejected(events)

    def test_messages_sse_allows_ping(self):
        events = messages_text_events()
        events.insert(1, {"type": "ping"})
        events.insert(4, {"type": "ping"})
        result = integration_mock.assert_messages_text_stream(
            messages_sse(events), "mock-flash", "test", {"content-type": "text/event-stream; charset=utf-8"},
        )
        self.assertEqual(result["content"], "ok")

    def test_messages_sse_rejects_wrong_content_type(self):
        self.assert_stream_rejected(messages_text_events(), {"content-type": "application/json"})

    def test_messages_json_rejects_wrong_content_type(self):
        payload = {"type": "message", "role": "assistant", "model": "mock-flash", "stop_reason": "end_turn", "usage": {"input_tokens": 20, "output_tokens": 8}, "content": [{"type": "text", "text": "ok"}]}
        with self.assertRaisesRegex(AssertionError, "Content-Type"):
            integration_mock.assert_messages_json(
                json.dumps(payload), "mock-flash", "test", "end_turn", {"content-type": "text/event-stream"},
            )

    def test_messages_text_stream_accepts_complete_response(self):
        result = integration_mock.assert_messages_text_stream(
            messages_sse(messages_text_events()), "mock-flash", "test", {"content-type": "text/event-stream"},
        )
        self.assertEqual(result, {"content": "ok", "done": True})

    def test_messages_sse_accepts_multiple_contiguous_text_deltas(self):
        events = messages_text_events("o")
        events.insert(3, {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "k"}})
        result = integration_mock.assert_messages_text_stream(
            messages_sse(events), "mock-flash", "test", {"content-type": "text/event-stream"},
        )
        self.assertEqual(result, {"content": "ok", "done": True})

    def test_messages_sse_rejects_delta_after_block_stop(self):
        events = messages_text_events("o")
        events.insert(4, {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "k"}})
        self.assert_stream_rejected(events)

    def test_messages_sse_rejects_multiple_deltas_with_wrong_index(self):
        events = messages_text_events("o")
        events.insert(3, {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "k"}})
        self.assert_stream_rejected(events)

    @staticmethod
    def tool_history_record() -> dict:
        return {"messages": [
            {"role": "user", "content": "lookup this"},
            {"role": "assistant", "content": [{
                "type": "tool_use", "id": "call_mock_1", "name": "lookup", "input": {"term": "mock"},
            }]},
            {"role": "user", "content": [{
                "type": "tool_result", "tool_use_id": "call_mock_1", "content": "failed", "is_error": True,
            }]},
        ]}

    def test_tool_history_accepts_matching_roles_order_and_ids(self):
        integration_mock.assert_messages_tool_error(self.tool_history_record())

    def test_tool_history_rejects_missing_tool_use(self):
        record = self.tool_history_record()
        record["messages"][1]["content"] = []
        with self.assertRaisesRegex(AssertionError, "tool_use"):
            integration_mock.assert_messages_tool_error(record)

    def test_tool_history_rejects_id_mismatch(self):
        record = self.tool_history_record()
        record["messages"][2]["content"][0]["tool_use_id"] = "wrong"
        with self.assertRaisesRegex(AssertionError, "tool_use_id"):
            integration_mock.assert_messages_tool_error(record)

    def test_tool_history_rejects_wrong_roles_or_order(self):
        cases = []
        wrong_assistant_role = self.tool_history_record()
        wrong_assistant_role["messages"][1]["role"] = "user"
        cases.append(wrong_assistant_role)
        wrong_result_role = self.tool_history_record()
        wrong_result_role["messages"][2]["role"] = "assistant"
        cases.append(wrong_result_role)
        wrong_order = self.tool_history_record()
        wrong_order["messages"][1], wrong_order["messages"][2] = wrong_order["messages"][2], wrong_order["messages"][1]
        cases.append(wrong_order)
        for record in cases:
            with self.subTest(messages=record["messages"]), self.assertRaisesRegex(AssertionError, "role|order"):
                integration_mock.assert_messages_tool_error(record)

    def test_tool_error_assertion_rejects_missing_or_false_is_error(self):
        for result in (
            {"type": "tool_result", "tool_use_id": "call_mock_1", "content": "failed"},
            {"type": "tool_result", "tool_use_id": "call_mock_1", "content": "failed", "is_error": False},
        ):
            record = self.tool_history_record()
            record["messages"][2]["content"] = [result]
            with self.subTest(result=result), self.assertRaisesRegex(AssertionError, "is_error"):
                integration_mock.assert_messages_tool_error(record)


class MessagesMainOrchestrationTests(unittest.TestCase):
    @contextmanager
    def boundaries(self, profile: str = "messages"):
        process = Mock()
        path = "/step_plan/v1/messages" if profile == "messages" else "/step_plan/v1/chat/completions"
        records = [
            {"path": path, "model": "mock-step-5", "body": {"model": "mock-step-5"}, "x_api_key_present": True, "x_api_key_sha256": authorization_fingerprint("validation-only"), "authorization_present": True, "authorization_sha256": authorization_fingerprint("Bearer validation-only")},
            {"path": path, "model": "mock-flash", "body": {"model": "mock-flash"}, "x_api_key_present": True, "x_api_key_sha256": authorization_fingerprint("validation-only"), "authorization_present": True, "authorization_sha256": authorization_fingerprint("Bearer validation-only")},
        ]
        models = {"data": [{"id": model} for model in [
            "step-router", "step-5-explicit", "step-3.7-flash-explicit",
            "step-router-v2", "vllm-sr/auto", "stepthesis/step5", "stepthesis/step37-flash",
        ]]}
        with (
            patch.object(integration_mock.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout="", stderr="")),
            patch.object(integration_mock.subprocess, "Popen", return_value=process),
            patch.object(integration_mock, "free_port", side_effect=[18080, 18081]),
            patch.object(integration_mock, "wait_http"),
            patch.object(integration_mock, "urlopen", return_value=io.BytesIO(json.dumps(models).encode())),
            patch.object(integration_mock.router, "start_router", return_value=0) as start,
            patch.object(integration_mock.router, "cleanup_owned_container", return_value=True) as cleanup,
            patch.object(integration_mock.verify, "run_verification", return_value={"summary": {"passed": True}}) as verification,
            patch.object(integration_mock.cache, "run_experiment", return_value={"status": "completed_mock"}) as cache_run,
            patch.object(integration_mock, "assert_cache_mock_coverage", return_value={"status": "completed_mock"}) as cache_assert,
            patch.object(integration_mock, "run_case", return_value={"case_id": "mock"}) as run_case,
            patch.object(integration_mock, "run_tool_loop", return_value={}) as tool_loop,
            patch.object(integration_mock, "run_stream_checks", return_value={}) as stream_checks,
            patch.object(integration_mock, "run_messages_checks", return_value={"requests": 6}) as messages_checks,
            patch.object(integration_mock, "read_records", return_value=records),
        ):
            yield {
                "process": process, "start": start, "cleanup": cleanup,
                "verification": verification, "cache_run": cache_run, "cache_assert": cache_assert,
                "run_case": run_case, "tool_loop": tool_loop, "stream_checks": stream_checks,
                "messages_checks": messages_checks,
            }

    def test_messages_main_skips_all_openai_checks_and_cleans_up(self):
        with self.boundaries() as mocked, redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(integration_mock.main("messages"), 0)
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["profile"], "messages")
        self.assertEqual(report["messages_checks"], {"requests": 6})
        for key in ("connectivity", "routing_cases", "routing_matrix", "tool_loop", "stream_checks", "cache_mock"):
            self.assertIsNone(report[key])
        mocked["verification"].assert_not_called()
        mocked["cache_run"].assert_not_called()
        mocked["cache_assert"].assert_not_called()
        mocked["run_case"].assert_not_called()
        mocked["tool_loop"].assert_not_called()
        mocked["stream_checks"].assert_not_called()
        mocked["messages_checks"].assert_called_once()
        self.assertEqual(mocked["start"].call_args.kwargs["profile"], "messages")
        mocked["cleanup"].assert_called_once()
        mocked["process"].terminate.assert_called_once_with()
        mocked["process"].wait.assert_called_once_with(timeout=10)

    def test_messages_main_failure_still_cleans_up_without_openai_checks(self):
        with self.boundaries() as mocked:
            mocked["messages_checks"].side_effect = RuntimeError("messages failed")
            with redirect_stderr(io.StringIO()) as stderr:
                self.assertEqual(integration_mock.main("messages"), 1)
        self.assertIn("messages failed", stderr.getvalue())
        mocked["verification"].assert_not_called()
        mocked["cache_run"].assert_not_called()
        mocked["cleanup"].assert_called_once()
        mocked["process"].terminate.assert_called_once_with()
        mocked["process"].wait.assert_called_once_with(timeout=10)

    def test_openai_main_keeps_full_verification_and_cache_behavior(self):
        with self.boundaries("openai") as mocked, redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(integration_mock.main("openai"), 0)
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["connectivity"], {"passed": True})
        self.assertEqual(report["cache_mock"], {"status": "completed_mock"})
        mocked["verification"].assert_called_once()
        mocked["cache_run"].assert_called_once()
        mocked["run_case"].assert_called()
        mocked["tool_loop"].assert_called_once()
        mocked["stream_checks"].assert_called_once()
        mocked["messages_checks"].assert_not_called()


class MessagesRequestChecksTests(unittest.TestCase):
    @contextmanager
    def transport(self, wrong_alias: bool = False, wrong_session: bool = False, wrong_model: bool = False):
        records = []
        requests = []

        def response(model: str, stop_reason: str, content: list[dict]) -> dict:
            return {
                "type": "message", "role": "assistant", "model": model,
                "content": content, "stop_reason": stop_reason, "stop_sequence": None,
                "usage": {"input_tokens": 20, "output_tokens": 8},
            }

        def post(_port, body, headers=None):
            requests.append(body)
            requested = body["model"]
            if requested == "step-5-explicit":
                provider, logical, decision = "mock-step-5", "step5", "step5-static"
            elif requested == "step-3.7-flash-explicit":
                provider, logical, decision = "mock-flash", "step37-flash", "flash-static"
            elif "Translate" in str(body["messages"][0]["content"]):
                provider, logical, decision = "mock-flash", "step37-flash", "flash-simple"
            else:
                provider, logical, decision = "mock-step-5", "step5", "step5-default"
            has_result = any(
                block.get("type") == "tool_result"
                for message in body["messages"] if isinstance(message.get("content"), list)
                for block in message["content"]
            )
            response_headers = {
                "x-vsr-selected-model": logical, "x-vsr-selected-decision": decision,
            }
            if body.get("stream"):
                events = messages_text_events()
                events[0]["message"]["model"] = provider
                response_headers["content-type"] = "text/event-stream"
                raw = messages_sse(events)
            else:
                if body.get("tools") and not has_result:
                    payload = response(provider, "tool_use", [{
                        "type": "tool_use", "id": "call_mock_1", "name": "lookup", "input": {"term": "mock"},
                    }])
                else:
                    text = "mock tool result received" if has_result else "ok"
                    payload = response(provider, "end_turn", [{"type": "text", "text": text}])
                response_headers["content-type"] = "application/json"
                raw = json.dumps(payload)
            if wrong_alias and len(requests) == 1:
                response_headers["x-vsr-selected-model"] = "step37-flash"
            if len(requests) >= 5 and body.get("tools") and has_result:
                response_headers["x-vsr-selected-decision"] = "step5-tool-loop"
            record = {
                "path": "/step_plan/v1/messages", "model": provider, "body": {**body, "model": provider},
                "messages": body["messages"], "x_api_key_present": True,
                "x_api_key_sha256": authorization_fingerprint("validation-only"),
                "session_affinity": (headers or {}).get("x-session-affinity"),
            }
            if wrong_model and len(requests) == 1:
                record["model"] = "mock-flash"
                record["body"]["model"] = "mock-flash"
            if wrong_session and len(requests) == 6:
                record["session_affinity"] = "different-session"
            records.append(record)
            return 200, response_headers, raw

        with patch.object(integration_mock, "post_messages", side_effect=post), patch.object(
            integration_mock, "read_records", side_effect=lambda _path: list(records),
        ):
            yield requests, records

    def test_explicit_aliases_and_session_affinity_are_checked(self):
        with self.transport() as (requests, records):
            result = integration_mock.run_messages_checks(1, Path("unused"))
        self.assertEqual(result["requests"], 6)
        self.assertEqual(result["explicit_aliases"], {
            "step-5-explicit": {"logical_model": "step5", "decision": "step5-static", "provider_model": "mock-step-5"},
            "step-3.7-flash-explicit": {"logical_model": "step37-flash", "decision": "flash-static", "provider_model": "mock-flash"},
        })
        self.assertTrue(result["session_affinity_stable"])
        self.assertEqual(result["tool_use_id"], "call_mock_1")
        self.assertEqual([body["model"] for body in requests[:2]], ["step-5-explicit", "step-3.7-flash-explicit"])
        self.assertEqual(records[4]["session_affinity"], records[5]["session_affinity"])

    def test_explicit_alias_route_mismatch_is_rejected(self):
        with self.transport(wrong_alias=True), self.assertRaisesRegex(AssertionError, "unexpected route"):
            integration_mock.run_messages_checks(1, Path("unused"))

    def test_explicit_alias_backend_model_mismatch_is_rejected(self):
        with self.transport(wrong_model=True), self.assertRaisesRegex(AssertionError, "backend model"):
            integration_mock.run_messages_checks(1, Path("unused"))

    def test_tool_loop_session_affinity_mismatch_is_rejected(self):
        with self.transport(wrong_session=True), self.assertRaisesRegex(AssertionError, "session affinity"):
            integration_mock.run_messages_checks(1, Path("unused"))
