from __future__ import annotations

import copy
import io
import json
import subprocess
import tempfile
import unittest
from collections import Counter
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, call, patch

from scripts import integration_mock
from scripts.mock_step_plan import authorization_fingerprint, build_mock_response, build_mock_stream_chunks
from step_router.router import render_config as real_render_config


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

        def render_config(_template, target, _env, profile="openai", policy="baseline"):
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
            patch.object(integration_mock, "run_dev_matrix", return_value={"cases": 0, "rows": []}),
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
    BASE_PROVIDERS = [
        "mock-step-5", "mock-flash", "mock-flash", "mock-flash", "mock-step-5", "mock-step-5",
    ]
    MATRIX_PROVIDERS = ["mock-step-5"] * 79 + ["mock-flash"] * 21

    @contextmanager
    def boundaries(self, profile: str = "messages"):
        process = Mock()
        process.wait.return_value = 0
        path = "/step_plan/v1/messages" if profile == "messages" else "/step_plan/v1/chat/completions"

        def make_record(model):
            return {
                "path": path,
                "model": model,
                "body": {"model": model},
                "x_api_key_present": True,
                "x_api_key_sha256": authorization_fingerprint("validation-only"),
                "authorization_present": True,
                "authorization_sha256": authorization_fingerprint("Bearer validation-only"),
            }

        if profile == "messages":
            records = [
                make_record(model) for model in self.BASE_PROVIDERS + self.MATRIX_PROVIDERS
            ]
        else:
            records = [make_record("mock-step-5"), make_record("mock-flash")]
        models = {"data": [{"id": model} for model in [
            "step-router", "step-5-explicit", "step-3.7-flash-explicit",
            "step-router-v2", "vllm-sr/auto", "stepthesis/step5", "stepthesis/step37-flash",
        ]]}
        initial_stats = {
            "enforcement": "hard", "hard_limit": 106, "accepted_requests": 0, "rejected_requests": 0,
        }
        final_stats = {
            "enforcement": "hard", "hard_limit": 106,
            "accepted_requests": len(records) if profile == "messages" else 0,
            "rejected_requests": 0,
        }

        def fake_messages_checks(_port, _mock_log, ledger=None):
            if ledger is not None:
                for index, provider in enumerate(self.BASE_PROVIDERS):
                    ledger.append({
                        "stage": "base_messages",
                        "label": f"base-{index}",
                        "mock_requests_before": index,
                        "mock_requests_after": index + 1,
                        "mock_requests_delta": 1,
                        "expected_provider_model": provider,
                        "provider_model": provider,
                        "path": "/step_plan/v1/messages",
                        "status": "PASS",
                    })
            return {"requests": 6}

        def fake_dev_matrix(_port, _mock_log, _policy, _profile, progress=None, ledger=None):
            if profile == "messages" and ledger is not None:
                for index, provider in enumerate(self.MATRIX_PROVIDERS):
                    cursor = len(self.BASE_PROVIDERS) + index
                    ledger.append({
                        "stage": "dev_matrix",
                        "case_id": f"case-{index}",
                        "case_index": index,
                        "mock_requests_before": cursor,
                        "mock_requests_after": cursor + 1,
                        "mock_requests_delta": 1,
                        "expected_provider_model": provider,
                        "provider_model": provider,
                        "path": "/step_plan/v1/messages",
                        "status": "PASS",
                    })
            return {"cases": 0, "rows": []}

        fetch_patch = (
            patch.object(integration_mock, "fetch_mock_stats", side_effect=[initial_stats, final_stats])
            if profile == "messages"
            else patch.object(integration_mock, "fetch_mock_stats", return_value=initial_stats)
        )
        with (
            patch.object(integration_mock.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout="", stderr="")),
            patch.object(integration_mock.subprocess, "Popen", return_value=process) as popen,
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
            patch.object(integration_mock, "run_messages_checks", side_effect=fake_messages_checks) as messages_checks,
            patch.object(integration_mock, "run_dev_matrix", side_effect=fake_dev_matrix) as dev_matrix,
            patch.object(integration_mock, "post_chat", side_effect=AssertionError("OpenAI chat used in Messages mode")) as post_chat,
            patch.object(integration_mock, "read_records", return_value=records),
            fetch_patch as fetch_stats,
        ):
            yield {
                "process": process, "start": start, "cleanup": cleanup, "popen": popen,
                "verification": verification, "cache_run": cache_run, "cache_assert": cache_assert,
                "run_case": run_case, "tool_loop": tool_loop, "stream_checks": stream_checks,
                "messages_checks": messages_checks, "dev_matrix": dev_matrix, "post_chat": post_chat,
                "fetch_stats": fetch_stats,
            }

    def test_messages_main_skips_all_openai_checks_and_cleans_up(self):
        with self.boundaries() as mocked, redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(integration_mock.main("messages"), 0)
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["profile"], "messages")
        self.assertEqual(report["policy"], "baseline")
        self.assertEqual(report["mock_post_budget"], 106)
        self.assertEqual(report["messages_checks"], {"requests": 6})
        self.assertEqual(report["dev_matrix"], {"cases": 0, "rows": []})
        accounting = report["request_accounting"]
        self.assertEqual(accounting["anomalies"], [])
        self.assertEqual(accounting["accepted_post_observed"], 106)
        self.assertEqual(accounting["provider_model_counts"], {"mock-step-5": 82, "mock-flash": 24})
        self.assertEqual(accounting["base_provider_model_counts"], {"mock-step-5": 3, "mock-flash": 3})
        self.assertEqual(accounting["matrix_provider_model_counts"], {"mock-step-5": 79, "mock-flash": 21})
        self.assertEqual(accounting["unattributed_requests"], 0)
        self.assertEqual(accounting["stats_initial"]["hard_limit"], 106)
        self.assertEqual(accounting["stats_final"]["accepted_requests"], 106)
        self.assertEqual(report["policy_identity"]["policy"], "baseline")
        self.assertIsNone(report["policy_identity"]["overlay_sha256"])
        self.assertEqual(report["policy_identity"]["candidate_keyword_signals_present"], [])
        self.assertEqual(report["matrix_statistics"]["total"], 100)
        self.assertEqual(report["matrix_statistics"]["executed"], 0)
        self.assertEqual(report["matrix_statistics"]["held_out"]["status"], "NOT_RUN")
        self.assertIsNone(report["matrix_statistics"]["held_out"]["coverage_rate"])
        self.assertEqual(report["matrix_statistics"]["auto_only"]["expected_step5"], 77)
        self.assertEqual(report["matrix_statistics"]["auto_only"]["expected_flash"], 20)
        for key in ("connectivity", "routing_cases", "routing_matrix", "tool_loop", "stream_checks", "cache_mock"):
            self.assertIsNone(report[key])
        mocked["verification"].assert_not_called()
        mocked["cache_run"].assert_not_called()
        mocked["cache_assert"].assert_not_called()
        mocked["run_case"].assert_not_called()
        mocked["tool_loop"].assert_not_called()
        mocked["stream_checks"].assert_not_called()
        mocked["messages_checks"].assert_called_once()
        mocked["post_chat"].assert_not_called()
        mocked["dev_matrix"].assert_called_once()
        self.assertEqual(mocked["dev_matrix"].call_args.args[2:], ("baseline", "messages"))
        self.assertEqual(mocked["fetch_stats"].call_count, 2)
        mock_command = mocked["popen"].call_args.args[0]
        self.assertIn("--max-requests", mock_command)
        self.assertEqual(mock_command[mock_command.index("--max-requests") + 1], "106")
        self.assertEqual(mocked["start"].call_args.kwargs["profile"], "messages")
        self.assertEqual(mocked["start"].call_args.kwargs["policy"], "baseline")
        self.assertEqual(mocked["start"].call_args.kwargs["pull"], "never")
        mocked["cleanup"].assert_called_once()
        mocked["process"].terminate.assert_called_once_with()
        mocked["process"].wait.assert_called_once_with(timeout=10)

    def test_messages_main_failure_still_cleans_up_without_openai_checks(self):
        with self.boundaries() as mocked:
            mocked["messages_checks"].side_effect = RuntimeError("messages failed")
            with redirect_stderr(io.StringIO()) as stderr:
                self.assertEqual(integration_mock.main("messages"), 1)
        failure = json.loads(stderr.getvalue())
        self.assertIn("messages failed", failure["detail"])
        progress = failure["progress"]
        matrix = progress["matrix"]
        self.assertEqual(matrix["completed"], [])
        self.assertEqual(matrix["failed"], [])
        self.assertEqual(len(matrix["not_run"]), 100)
        self.assertEqual(matrix["not_run"], matrix["expected_case_ids"])
        self.assertIsInstance(progress["request_accounting"], dict)
        mocked["verification"].assert_not_called()
        mocked["cache_run"].assert_not_called()
        mocked["cleanup"].assert_called_once()
        mocked["process"].terminate.assert_called_once_with()
        mocked["process"].wait.assert_called_once_with(timeout=10)

    def test_messages_main_rejects_invalid_initial_mock_stats(self):
        with self.boundaries() as mocked:
            mocked["fetch_stats"].side_effect = [
                {"enforcement": "disabled", "hard_limit": None, "accepted_requests": 0, "rejected_requests": 0},
                {"enforcement": "hard", "hard_limit": 106, "accepted_requests": 0, "rejected_requests": 0},
            ]
            with redirect_stderr(io.StringIO()) as stderr:
                self.assertEqual(integration_mock.main("messages"), 1)
        self.assertIn("enforcement is not hard", stderr.getvalue())
        mocked["start"].assert_not_called()
        mocked["cleanup"].assert_not_called()
        mocked["messages_checks"].assert_not_called()
        mocked["dev_matrix"].assert_not_called()
        mocked["process"].terminate.assert_called_once_with()

    def test_openai_main_keeps_full_verification_and_cache_behavior(self):
        with self.boundaries("openai") as mocked, redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(integration_mock.main("openai"), 0)
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["connectivity"], {"passed": True})
        self.assertEqual(report["cache_mock"], {"status": "completed_mock"})
        self.assertIsNone(report["mock_post_budget"])
        mocked["verification"].assert_called_once()
        mocked["cache_run"].assert_called_once()
        mocked["run_case"].assert_called()
        mocked["tool_loop"].assert_called_once()
        mocked["stream_checks"].assert_called_once()
        mocked["dev_matrix"].assert_called_once()
        self.assertEqual(mocked["dev_matrix"].call_args.args[2:], ("baseline", "openai"))
        mocked["messages_checks"].assert_not_called()
        mock_command = mocked["popen"].call_args.args[0]
        self.assertNotIn("--max-requests", mock_command)
        mocked["fetch_stats"].assert_not_called()

    def test_messages_main_rejects_policy_identity_mismatch_before_start(self):
        with self.boundaries() as mocked:
            mocked["start"].side_effect = None
            with patch.object(
                integration_mock, "verify_policy_identity",
                side_effect=AssertionError("policy identity mismatch"),
            ), redirect_stderr(io.StringIO()) as stderr:
                self.assertEqual(integration_mock.main("messages"), 1)
        self.assertIn("policy identity mismatch", stderr.getvalue())
        mocked["start"].assert_not_called()
        mocked["cleanup"].assert_not_called()
        mocked["messages_checks"].assert_not_called()
        mocked["dev_matrix"].assert_not_called()
        mocked["process"].terminate.assert_called_once_with()

    def test_messages_main_report_includes_complete_matrix_statistics(self):
        cases = integration_mock.load_dev_cases()

        def complete_dev_matrix(_port, _mock_log, policy, _profile, progress=None, ledger=None):
            rows = []
            for index, case in enumerate(cases):
                expected = integration_mock.policy_expectation(case, policy)
                model = expected["logical_model"]
                provider = integration_mock.PROVIDER_MODELS[model]
                rows.append({
                    "case_id": case["case_id"],
                    "status": "PASS",
                    "selected_model": model,
                    "decision": expected["acceptable_decisions"][0],
                    "provider_model": provider,
                    "mock_requests_delta": 1,
                    "evidence": {"checks": {}},
                })
                if ledger is not None:
                    cursor = 6 + index
                    ledger.append({
                        "stage": "dev_matrix",
                        "case_id": case["case_id"],
                        "case_index": index,
                        "mock_requests_before": cursor,
                        "mock_requests_after": cursor + 1,
                        "mock_requests_delta": 1,
                        "expected_provider_model": provider,
                        "provider_model": provider,
                        "body_model": provider,
                        "path": "/step_plan/v1/messages",
                        "x_api_key_present": True,
                        "x_api_key_fingerprint_match": True,
                        "authorization_present": True,
                        "authorization_fingerprint_match": True,
                        "upstream_available": True,
                        "status": "PASS",
                    })
            if progress is not None:
                progress["matrix"] = {
                    "expected_cases": len(cases),
                    "expected_case_ids": [case["case_id"] for case in cases],
                    "completed": rows,
                    "completed_case_ids": [case["case_id"] for case in cases],
                    "failed": [],
                    "failed_case_ids": [],
                    "not_run": [],
                    "current": None,
                }
            return {"cases": len(rows), "rows": rows}

        with self.boundaries() as mocked, redirect_stdout(io.StringIO()) as stdout:
            mocked["dev_matrix"].side_effect = complete_dev_matrix
            self.assertEqual(integration_mock.main("messages"), 0)
        report = json.loads(stdout.getvalue())
        stats = report["matrix_statistics"]
        self.assertEqual(stats["total"], 100)
        self.assertEqual(stats["executed"], 100)
        self.assertEqual(stats["passed"], 100)
        self.assertEqual(stats["failed"], 0)
        self.assertEqual(stats["not_run"], 0)
        self.assertEqual(stats["all"]["actual_step5"], 79)
        self.assertEqual(stats["all"]["actual_flash"], 21)
        self.assertEqual(stats["held_out"]["status"], "OBSERVED")
        self.assertEqual(stats["held_out"]["coverage_rate"], 1.0)
        self.assertEqual(stats["must_step5"]["error_downgrade_count"], 12)
        self.assertEqual(stats["route_mismatch_count"], 0)
        self.assertEqual(report["policy_identity"]["policy"], "baseline")
        self.assertEqual(report["policy_identity"]["template_sha256"], integration_mock._sha256_file(
            integration_mock.ROOT / "config" / "router.yaml",
        ))

    def test_failure_evidence_includes_partial_matrix_statistics(self):
        cases = integration_mock.load_dev_cases()
        completed_rows = []
        for case in cases[:43]:
            expected = integration_mock.policy_expectation(case, "baseline")
            model = expected["logical_model"]
            completed_rows.append({
                "case_id": case["case_id"],
                "status": "PASS",
                "selected_model": model,
                "decision": expected["acceptable_decisions"][0],
                "provider_model": integration_mock.PROVIDER_MODELS[model],
                "mock_requests_delta": 1,
                "evidence": {"checks": {}},
            })
        failed_case = cases[43]
        failed_expected = integration_mock.policy_expectation(failed_case, "baseline")
        partial_matrix = {
            "expected_cases": len(cases),
            "expected_case_ids": [case["case_id"] for case in cases],
            "completed": completed_rows,
            "completed_case_ids": [case["case_id"] for case in cases[:43]],
            "failed": [{
                "case_id": failed_case["case_id"],
                "error": "transit failed",
                "evidence": {
                    "router_response": {
                        "selected_model": failed_expected["logical_model"],
                        "selected_decision": failed_expected["acceptable_decisions"][0],
                    },
                    "checks": {"messages_transit": {"status": "failed"}},
                    "upstream": {"request": {"model": "mock-step-5"}},
                },
            }],
            "failed_case_ids": [failed_case["case_id"]],
            "not_run": [case["case_id"] for case in cases[44:]],
            "current": {"case_id": failed_case["case_id"], "error": "transit failed"},
        }

        def partial_dev_matrix(_port, _mock_log, _policy, _profile, progress=None, ledger=None):
            progress["stage"] = "dev_matrix"
            progress["matrix"] = partial_matrix
            raise AssertionError("dev matrix failed")

        with tempfile.TemporaryDirectory() as tmp:
            evidence_dir = Path(tmp) / "evidence"
            with self.boundaries() as mocked, redirect_stderr(io.StringIO()):
                mocked["dev_matrix"].side_effect = partial_dev_matrix
                self.assertEqual(integration_mock.main("messages", "baseline", evidence_dir), 1)
            failure_files = list(evidence_dir.glob("failure-messages-baseline-*.json"))
            self.assertEqual(len(failure_files), 1)
            failure = json.loads(failure_files[0].read_text(encoding="utf-8"))
            progress = failure["progress"]
            stats = progress["matrix_statistics"]
            self.assertEqual(stats["executed"], 44)
            self.assertEqual(stats["passed"], 43)
            self.assertEqual(stats["failed"], 1)
            self.assertEqual(stats["not_run"], 56)
            self.assertEqual(stats["allow_flash"]["executed"], 22)
            self.assertEqual(stats["allow_flash"]["actual_flash"], 2)
            self.assertEqual(stats["allow_flash"]["actual_step5"], 20)
            self.assertEqual(stats["allow_flash"]["other_policy_expected_flash_executed"], 16)
            self.assertEqual(stats["allow_flash"]["actual_step5_other_policy_expected_flash"], 16)
            self.assertEqual(stats["must_step5"]["error_downgrade_count"], 2)
            self.assertEqual(stats["held_out"]["status"], "NOT_RUN")
            self.assertIsNone(stats["held_out"]["coverage_rate"])
            self.assertEqual(stats["transport_or_protocol_failure_count"], 1)
            self.assertEqual(stats["transport_or_protocol_failure_case_ids"], ["tool-loop-parallel"])
            self.assertEqual(progress["policy_identity"]["policy"], "baseline")
            self.assertNotIn("matrix_statistics_error", progress)

    def _complete_dev_matrix(self, policy, cases):
        def complete_dev_matrix(_port, _mock_log, matrix_policy, _profile, progress=None, ledger=None):
            rows = []
            for index, case in enumerate(cases):
                expected = integration_mock.policy_expectation(case, matrix_policy)
                model = expected["logical_model"]
                provider = integration_mock.PROVIDER_MODELS[model]
                rows.append({
                    "case_id": case["case_id"],
                    "status": "PASS",
                    "selected_model": model,
                    "decision": expected["acceptable_decisions"][0],
                    "provider_model": provider,
                    "mock_requests_delta": 1,
                    "evidence": {"checks": {}},
                })
                if ledger is not None:
                    cursor = 6 + index
                    ledger.append({
                        "stage": "dev_matrix",
                        "case_id": case["case_id"],
                        "case_index": index,
                        "mock_requests_before": cursor,
                        "mock_requests_after": cursor + 1,
                        "mock_requests_delta": 1,
                        "expected_provider_model": provider,
                        "provider_model": provider,
                        "body_model": provider,
                        "path": "/step_plan/v1/messages",
                        "x_api_key_present": True,
                        "x_api_key_fingerprint_match": True,
                        "authorization_present": True,
                        "authorization_fingerprint_match": True,
                        "upstream_available": True,
                        "status": "PASS",
                    })
            if progress is not None:
                progress["matrix"] = {
                    "expected_cases": len(cases),
                    "expected_case_ids": [case["case_id"] for case in cases],
                    "completed": rows,
                    "completed_case_ids": [case["case_id"] for case in cases],
                    "failed": [],
                    "failed_case_ids": [],
                    "not_run": [],
                    "current": None,
                }
            return {"cases": len(rows), "rows": rows}
        return complete_dev_matrix

    def test_a1_t01_compute_matrix_statistics_exception_returns_nonzero(self):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with self.boundaries() as mocked:
            with patch.object(
                integration_mock, "compute_matrix_statistics",
                side_effect=RuntimeError("statistics exploded"),
            ), redirect_stdout(stdout), redirect_stderr(stderr):
                rc = integration_mock.main("messages", "baseline")
        self.assertNotEqual(rc, 0)
        self.assertEqual(stdout.getvalue(), "")
        failure = json.loads(stderr.getvalue())
        self.assertEqual(failure["status"], "failed")
        self.assertIn("statistics exploded", failure["detail"])
        progress = failure["progress"]
        self.assertIn("RuntimeError: statistics exploded", progress["matrix_statistics_error"])
        self.assertIsNone(progress["matrix_statistics"])
        self.assertIsInstance(progress["matrix"], dict)
        self.assertIsInstance(progress["request_accounting"], dict)
        self.assertIsInstance(progress["policy_identity"], dict)
        self.assertTrue(progress["cleanup_ok"])
        self.assertTrue(progress["mock_stopped"])
        mocked["cleanup"].assert_called_once()
        mocked["process"].terminate.assert_called_once_with()
        mocked["process"].wait.assert_called_once_with(timeout=10)

    def test_a1_t02_results_from_matrix_progress_exception_returns_nonzero(self):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with self.boundaries() as mocked:
            with patch.object(
                integration_mock, "results_from_matrix_progress",
                side_effect=RuntimeError("results exploded"),
            ), redirect_stdout(stdout), redirect_stderr(stderr):
                rc = integration_mock.main("messages", "baseline")
        self.assertNotEqual(rc, 0)
        failure = json.loads(stderr.getvalue())
        self.assertIn("results exploded", failure["detail"])
        progress = failure["progress"]
        self.assertIn("RuntimeError: results exploded", progress["matrix_statistics_error"])
        self.assertTrue(progress["cleanup_ok"])
        self.assertTrue(progress["mock_stopped"])
        mocked["cleanup"].assert_called_once()
        mocked["process"].terminate.assert_called_once_with()

    def test_a1_t03_invalid_matrix_statistics_objects_rejected(self):
        for value in (None, "bad", [], {}, 0, {"policy": "baseline"}):
            with self.subTest(value=value):
                stderr = io.StringIO()
                with self.boundaries() as mocked:
                    with patch.object(
                        integration_mock, "compute_matrix_statistics", return_value=value,
                    ), redirect_stderr(stderr), redirect_stdout(io.StringIO()):
                        rc = integration_mock.main("messages", "baseline")
                self.assertNotEqual(rc, 0)
                failure = json.loads(stderr.getvalue())
                self.assertEqual(failure["status"], "failed")
                self.assertIn("matrix statistics", failure["detail"].lower())
                self.assertTrue(failure["progress"]["cleanup_ok"])
                mocked["cleanup"].assert_called_once()

    def test_a1_t04_wrong_policy_or_fixture_statistics_rejected(self):
        original = integration_mock.compute_matrix_statistics

        def mutate_and_return(mutator):
            def wrapped(cases, policy, results_doc):
                stats = copy.deepcopy(original(cases, policy, results_doc))
                mutator(stats)
                return stats
            return wrapped

        mutations = {
            "wrong_policy": (lambda stats: stats.update(policy="lightweight-dev"), "policy mismatch"),
            "wrong_fixture": (lambda stats: stats.update(fixture_digest="0" * 64), "fixture digest mismatch"),
            "wrong_total": (lambda stats: stats.update(total=87), "total"),
            "wrong_partition": (lambda stats: stats.update(passed=87, failed=1), "passed"),
            "anomalies": (lambda stats: stats.update(anomalies=["invalid_result_status:x"]), "anomalies"),
            "all_bucket_mismatch": (lambda stats: stats["all"].update(not_run=0), "all.not_run"),
        }
        for name, (mutator, pattern) in mutations.items():
            with self.subTest(name=name):
                stderr = io.StringIO()
                with self.boundaries() as mocked:
                    with patch.object(
                        integration_mock, "compute_matrix_statistics",
                        side_effect=mutate_and_return(mutator),
                    ), redirect_stderr(stderr), redirect_stdout(io.StringIO()):
                        rc = integration_mock.main("messages", "baseline")
                self.assertNotEqual(rc, 0)
                failure = json.loads(stderr.getvalue())
                self.assertIn(pattern, failure["detail"])
                self.assertTrue(failure["progress"]["cleanup_ok"])
                mocked["cleanup"].assert_called_once()

    def test_a1_t05_matrix_failure_preserved_when_statistics_also_fail(self):
        cases = integration_mock.load_dev_cases()

        def failing_matrix(_port, _mock_log, _policy, _profile, progress=None, ledger=None):
            progress["matrix"] = integration_mock.new_matrix_state(cases)
            progress["stage"] = "dev_matrix"
            raise AssertionError("matrix business failure")

        stdout = io.StringIO()
        stderr = io.StringIO()
        with self.boundaries() as mocked:
            mocked["dev_matrix"].side_effect = failing_matrix
            with patch.object(
                integration_mock, "compute_matrix_statistics",
                side_effect=RuntimeError("statistics secondary failure"),
            ), redirect_stdout(stdout), redirect_stderr(stderr):
                rc = integration_mock.main("messages", "baseline")
        self.assertNotEqual(rc, 0)
        failure = json.loads(stderr.getvalue())
        self.assertEqual(failure["detail"], "matrix business failure")
        progress = failure["progress"]
        self.assertIn("RuntimeError: statistics secondary failure", progress["matrix_statistics_error"])
        self.assertIn("matrix", progress)
        self.assertIn("request_accounting", progress)
        self.assertIn("policy_identity", progress)
        self.assertTrue(progress["cleanup_ok"])
        self.assertTrue(progress["mock_stopped"])
        mocked["cleanup"].assert_called_once()
        mocked["process"].terminate.assert_called_once_with()

    def test_a1_t06_statistics_failure_still_cleans_up(self):
        stderr = io.StringIO()
        with self.boundaries() as mocked:
            with patch.object(
                integration_mock, "compute_matrix_statistics",
                side_effect=RuntimeError("cleanup still required"),
            ), redirect_stderr(stderr), redirect_stdout(io.StringIO()):
                rc = integration_mock.main("messages", "baseline")
        self.assertNotEqual(rc, 0)
        failure = json.loads(stderr.getvalue())
        progress = failure["progress"]
        self.assertTrue(progress["cleanup_ok"])
        self.assertTrue(progress["mock_stopped"])
        self.assertIsInstance(progress["request_accounting"], dict)
        self.assertIsInstance(progress["policy_identity"], dict)
        mocked["cleanup"].assert_called_once()
        mocked["process"].terminate.assert_called_once_with()
        mocked["process"].wait.assert_called_once_with(timeout=10)

    def test_a1_t07_candidate_success_path_unaffected(self):
        cases = integration_mock.load_dev_cases()

        def make_record(model):
            return {
                "path": "/step_plan/v1/messages",
                "model": model,
                "body": {"model": model},
                "x_api_key_present": True,
                "x_api_key_sha256": authorization_fingerprint("validation-only"),
                "authorization_present": True,
                "authorization_sha256": authorization_fingerprint("Bearer validation-only"),
            }

        base_models = ["mock-step-5", "mock-flash", "mock-flash", "mock-flash", "mock-step-5", "mock-step-5"]
        matrix_models = []
        for case in cases:
            model = integration_mock.policy_expectation(case, "lightweight-dev")["logical_model"]
            matrix_models.append(integration_mock.PROVIDER_MODELS[model])
        candidate_records = [make_record(model) for model in base_models + matrix_models]
        stdout = io.StringIO()
        with self.boundaries() as mocked:
            mocked["dev_matrix"].side_effect = self._complete_dev_matrix("lightweight-dev", cases)
            with patch.object(integration_mock, "read_records", return_value=candidate_records):
                with redirect_stdout(stdout), redirect_stderr(io.StringIO()):
                    rc = integration_mock.main("messages", "lightweight-dev")
        self.assertEqual(rc, 0)
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["policy"], "lightweight-dev")
        stats = report["matrix_statistics"]
        self.assertEqual(stats["policy"], "lightweight-dev")
        self.assertEqual(stats["all"]["actual_step5"], 63)
        self.assertEqual(stats["all"]["actual_flash"], 37)
        self.assertEqual(stats["must_step5"]["error_downgrade_count"], 0)
        self.assertEqual(stats["held_out"]["actual_step5"], 2)
        self.assertEqual(stats["held_out"]["actual_flash"], 6)
        self.assertEqual(report["policy_identity"]["policy"], "lightweight-dev")
        self.assertIsNotNone(report["policy_identity"]["overlay_sha256"])

    def test_a1_t08_openai_and_non_matrix_paths_unaffected(self):
        stdout = io.StringIO()
        with self.boundaries("openai") as mocked, redirect_stdout(stdout):
            rc = integration_mock.main("openai")
        self.assertEqual(rc, 0)
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["status"], "passed")
        self.assertIsNone(report["matrix_statistics"])
        self.assertIsNone(report["policy_identity"])
        mocked["cleanup"].assert_called_once()

    def test_failure_evidence_file_preserves_progress_and_cleanup(self):
        process = Mock()
        process.wait.return_value = 0
        models = {"data": [{"id": model} for model in [
            "step-router", "step-5-explicit", "step-3.7-flash-explicit",
            "step-router-v2", "vllm-sr/auto", "stepthesis/step5", "stepthesis/step37-flash",
        ]]}
        initial_stats = {
            "enforcement": "hard", "hard_limit": 106, "accepted_requests": 0, "rejected_requests": 0,
        }
        final_stats = {
            "enforcement": "hard", "hard_limit": 106, "accepted_requests": 0, "rejected_requests": 0,
        }

        def fake_render(_template, target, _env, profile="openai", policy="baseline"):
            return real_render_config(
                _template, target, _env, profile=profile, policy=policy,
            )

        def fake_dev_matrix(_port, _mock_log, _policy, _profile, progress=None, ledger=None):
            progress["stage"] = "dev_matrix"
            progress["matrix"] = {
                "expected_cases": 2,
                "expected_case_ids": ["ok", "bad", "never"],
                "completed": [{"case_id": "ok", "status": "PASS"}],
                "completed_case_ids": ["ok"],
                "failed": [{"case_id": "bad", "error": "routing mismatch"}],
                "failed_case_ids": ["bad"],
                "current": {"case_id": "bad", "error": "routing mismatch"},
                "not_run": ["never"],
            }
            raise AssertionError("dev matrix failed")

        with tempfile.TemporaryDirectory() as tmp:
            evidence_dir = Path(tmp) / "evidence"
            with (
                patch.object(integration_mock.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout="", stderr="")),
                patch.object(integration_mock.subprocess, "Popen", return_value=process),
                patch.object(integration_mock, "free_port", side_effect=[18080, 18081]),
                patch.object(integration_mock, "wait_http"),
                patch.object(integration_mock, "urlopen", return_value=io.BytesIO(json.dumps(models).encode())),
                patch.object(integration_mock, "fetch_mock_stats", side_effect=[initial_stats, final_stats]),
                patch.object(integration_mock.router, "render_config", side_effect=fake_render),
                patch.object(integration_mock.router, "validate_rendered_backends"),
                patch.object(integration_mock.router, "start_router", return_value=0),
                patch.object(integration_mock.router, "cleanup_owned_container", return_value=True) as cleanup,
                patch.object(integration_mock, "run_messages_checks", return_value={"requests": 6}),
                patch.object(integration_mock, "run_dev_matrix", side_effect=fake_dev_matrix),
                redirect_stderr(io.StringIO()) as stderr,
            ):
                result = integration_mock.main("messages", "baseline", evidence_dir)
            self.assertEqual(result, 1)
            self.assertIn("dev matrix failed", stderr.getvalue())
            cleanup.assert_called_once()
            failure_files = list(evidence_dir.glob("failure-messages-baseline-*.json"))
            self.assertEqual(len(failure_files), 1)
            failure = json.loads(failure_files[0].read_text(encoding="utf-8"))
            self.assertEqual(failure["status"], "failed")
            self.assertEqual(failure["detail"], "dev matrix failed")
            progress = failure["progress"]
            self.assertEqual(progress["profile"], "messages")
            self.assertEqual(progress["policy"], "baseline")
            self.assertEqual(progress["stage"], "dev_matrix")
            self.assertEqual(progress["matrix"]["completed"], [{"case_id": "ok", "status": "PASS"}])
            self.assertEqual(progress["matrix"]["failed_case_ids"], ["bad"])
            self.assertEqual(progress["matrix"]["current"]["case_id"], "bad")
            self.assertEqual(progress["matrix"]["not_run"], ["never"])
            self.assertIsInstance(progress["request_accounting"], dict)
            self.assertEqual(progress["request_accounting"]["stats_final"], final_stats)
            self.assertIsInstance(progress["policy_identity"], dict)
            self.assertEqual(progress["policy_identity"]["policy"], "baseline")
            self.assertIsNone(progress["policy_identity"]["overlay_sha256"])
            self.assertIn("matrix_statistics_error", progress)
            self.assertTrue(progress["cleanup_ok"])
            self.assertTrue(progress["mock_stopped"])
            self.assertEqual(failure["evidence_file"], str(failure_files[0]))
        process.terminate.assert_called_once_with()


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

    def test_run_messages_checks_records_six_request_ledger(self):
        with self.transport() as (_requests, _records):
            ledger: list[dict] = []
            result = integration_mock.run_messages_checks(1, Path("unused"), ledger=ledger)
        self.assertEqual(result["requests"], 6)
        self.assertEqual(len(ledger), 6)
        self.assertTrue(all(entry["status"] == "PASS" for entry in ledger))
        counts = Counter(entry["provider_model"] for entry in ledger)
        self.assertEqual(counts, {"mock-step-5": 3, "mock-flash": 3})
        self.assertEqual(Counter(entry["expected_provider_model"] for entry in ledger), counts)
        self.assertEqual([entry["mock_requests_before"] for entry in ledger], [0, 1, 2, 3, 4, 5])
        self.assertEqual([entry["mock_requests_after"] for entry in ledger], [1, 2, 3, 4, 5, 6])

    def test_explicit_alias_route_mismatch_is_rejected(self):
        with self.transport(wrong_alias=True), self.assertRaisesRegex(AssertionError, "unexpected route"):
            integration_mock.run_messages_checks(1, Path("unused"))

    def test_explicit_alias_backend_model_mismatch_is_rejected(self):
        with self.transport(wrong_model=True), self.assertRaisesRegex(AssertionError, "backend model"):
            integration_mock.run_messages_checks(1, Path("unused"))

    def test_tool_loop_session_affinity_mismatch_is_rejected(self):
        with self.transport(wrong_session=True), self.assertRaisesRegex(AssertionError, "session affinity"):
            integration_mock.run_messages_checks(1, Path("unused"))


class OpenAIToolContractTests(unittest.TestCase):
    READ_FILE_TOOL = {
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

    def upstream(self, tools: list | None = None) -> dict:
        body: dict = {"model": "mock-step-5", "messages": [{"role": "user", "content": "hi"}]}
        if tools is not None:
            body["tools"] = tools
        return body

    def call(self, name: str = "read_file", arguments: object = '{"path":"mock/note.txt"}', call_id: str = "call_mock_1") -> dict:
        return {
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        }

    def test_read_file_contract_accepts_declared_path(self):
        integration_mock.assert_valid_tool_calls(
            [self.call()], "test", self.upstream([self.READ_FILE_TOOL]),
        )

    def test_lookup_contract_accepts_existing_term_arguments(self):
        integration_mock.assert_valid_tool_calls(
            [self.call("lookup", '{"term":"mock"}')], "test", self.upstream(TOOLS),
        )

    def test_contract_rejects_undeclared_tool_name(self):
        with self.assertRaisesRegex(AssertionError, "undeclared tool"):
            integration_mock.assert_valid_tool_calls(
                [self.call("other", '{"path":"mock/note.txt"}')], "test",
                self.upstream([self.READ_FILE_TOOL]),
            )

    def test_contract_rejects_tool_calls_without_declared_tools(self):
        with self.assertRaisesRegex(AssertionError, "without declared tools"):
            integration_mock.assert_valid_tool_calls([self.call()], "test", self.upstream())

    def test_contract_rejects_read_file_term_misuse_and_missing_path(self):
        for arguments, pattern in (
            ('{"term":"mock"}', "missing required field"),
            ("{}", "missing required field"),
        ):
            with self.subTest(arguments=arguments):
                with self.assertRaisesRegex(AssertionError, pattern):
                    integration_mock.assert_valid_tool_calls(
                        [self.call(arguments=arguments)], "test",
                        self.upstream([self.READ_FILE_TOOL]),
                    )

    def test_contract_rejects_wrong_basic_types(self):
        for value in (123, None, ["x"], {"x": 1}, True):
            with self.subTest(value=value):
                arguments = json.dumps({"path": value})
                with self.assertRaisesRegex(AssertionError, "type mismatch"):
                    integration_mock.assert_valid_tool_calls(
                        [self.call(arguments=arguments)], "test",
                        self.upstream([self.READ_FILE_TOOL]),
                    )

    def test_contract_rejects_valid_json_that_is_not_an_object(self):
        for arguments in ("[]", '"text"', "1", "null", "true"):
            with self.subTest(arguments=arguments):
                with self.assertRaisesRegex(AssertionError, "JSON object"):
                    integration_mock.assert_valid_tool_calls(
                        [self.call(arguments=arguments)], "test",
                        self.upstream([self.READ_FILE_TOOL]),
                    )

    def test_contract_rejects_extra_fields(self):
        with self.assertRaisesRegex(AssertionError, "unexpected field"):
            integration_mock.assert_valid_tool_calls(
                [self.call(arguments='{"path":"mock/note.txt","extra":1}')], "test",
                self.upstream([self.READ_FILE_TOOL]),
            )

    def test_openai_sse_read_file_arguments_assemble_to_valid_path(self):
        chunks = build_mock_stream_chunks({
            "model": "mock-flash",
            "messages": [{"role": "user", "content": "Read README.md"}],
            "tools": [self.READ_FILE_TOOL],
            "stream_options": {"include_usage": True},
        })
        raw = "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        summary = integration_mock.summarize_response(raw, stream=True)
        self.assertEqual(summary["finish_reason"], "tool_calls")
        call = summary["message"]["tool_calls"][0]
        self.assertEqual(call["function"]["name"], "read_file")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"path": "mock/note.txt"})
        integration_mock.assert_valid_tool_calls(
            summary["message"]["tool_calls"], "sse",
            {"model": "mock-flash", "messages": [], "tools": [self.READ_FILE_TOOL]},
        )

    def test_openai_json_read_file_arguments_are_valid(self):
        response = build_mock_response({
            "model": "mock-flash",
            "messages": [{"role": "user", "content": "Read README.md"}],
            "tools": [self.READ_FILE_TOOL],
        })
        call = response["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(json.loads(call["function"]["arguments"]), {"path": "mock/note.txt"})

    def test_openai_tool_choice_none_and_tool_result_do_not_emit_tool_calls(self):
        none_body = {
            "model": "mock-step-5",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [self.READ_FILE_TOOL],
            "tool_choice": "none",
        }
        none_response = build_mock_response(none_body)
        self.assertEqual(none_response["choices"][0]["finish_reason"], "stop")
        self.assertNotIn("tool_calls", none_response["choices"][0]["message"])
        history_body = {
            "model": "mock-step-5",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": None, "tool_calls": [self.call()]},
                {"role": "tool", "tool_call_id": "call_mock_1", "content": "result"},
            ],
            "tools": [self.READ_FILE_TOOL],
        }
        history_response = build_mock_response(history_body)
        self.assertEqual(history_response["choices"][0]["finish_reason"], "stop")
        self.assertEqual(
            history_response["choices"][0]["message"]["content"], "mock tool result received",
        )
        self.assertNotIn("tool_calls", history_response["choices"][0]["message"])
