from __future__ import annotations

import copy
import io
import json
import subprocess
import unittest
from contextlib import redirect_stderr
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

        def render_config(_template, target, _env):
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
