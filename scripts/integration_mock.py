from __future__ import annotations

import json
import argparse
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from step_router import cache, router, verify
from scripts.mock_step_plan import authorization_fingerprint

OWNER_LABEL = "step_router.integration"
FIXTURE = ROOT / "tests" / "fixtures" / "routing_cases.json"
EXPECTED_AUTH_SHA256 = authorization_fingerprint("Bearer validation-only")
EXPECTED_API_KEY_SHA256 = authorization_fingerprint("validation-only")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_http(url: str, timeout: float = 120) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(1)
    raise TimeoutError(url)


def post_chat(port: int, body: dict[str, Any]) -> tuple[int, dict[str, str], str]:
    request = Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream" if body.get("stream") else "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=60) as response:
        return response.status, {key.lower(): value for key, value in response.headers.items()}, response.read().decode("utf-8")


def post_messages(
    port: int, body: dict[str, Any], headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], str]:
    request = Request(
        f"http://127.0.0.1:{port}/v1/messages",
        data=json.dumps(body, ensure_ascii=False).encode(),
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if body.get("stream") else "application/json",
            "anthropic-version": "2023-06-01",
            **(headers or {}),
        },
        method="POST",
    )
    with urlopen(request, timeout=60) as response:
        return response.status, {key.lower(): value for key, value in response.headers.items()}, response.read().decode("utf-8")


def parse_messages_sse(raw: str) -> list[dict[str, Any]]:
    events = []
    for block in raw.strip().split("\n\n"):
        data = next((line[5:].strip() for line in block.splitlines() if line.startswith("data:")), "")
        if data:
            events.append(json.loads(data))
    return events


def assert_messages_auth(record: dict[str, Any], label: str) -> None:
    if record.get("path") != "/step_plan/v1/messages":
        raise AssertionError(f"{label}: unexpected Messages backend path {record.get('path')!r}")
    if not record.get("x_api_key_present") or record.get("x_api_key_sha256") != EXPECTED_API_KEY_SHA256:
        raise AssertionError(f"{label}: x-api-key fingerprint mismatch")


def assert_messages_backend(record: dict[str, Any], model: str, label: str) -> None:
    assert_messages_auth(record, label)
    if record.get("model") != model or record.get("body", {}).get("model") != model:
        raise AssertionError(f"{label}: Messages backend model mismatch")


def assert_messages_tool_error(record: dict[str, Any]) -> None:
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        raise AssertionError("Messages tool loop is missing assistant tool_use or user tool_result history")
    assistant, user = messages[-2:]
    if not isinstance(assistant, dict) or assistant.get("role") != "assistant":
        raise AssertionError("Messages tool loop role/order must end with assistant tool_use followed by user tool_result")
    if not isinstance(user, dict) or user.get("role") != "user":
        raise AssertionError("Messages tool loop tool_result role/order is invalid")
    assistant_content = assistant.get("content")
    user_content = user.get("content")
    if not isinstance(assistant_content, list) or not isinstance(user_content, list):
        raise AssertionError("Messages tool loop tool_use/tool_result content must be lists")
    tool_uses = [block for block in assistant_content if isinstance(block, dict) and block.get("type") == "tool_use"]
    results = [block for block in user_content if isinstance(block, dict) and block.get("type") == "tool_result"]
    if len(tool_uses) != 1:
        raise AssertionError("Messages tool loop must preserve exactly one assistant tool_use")
    if len(results) != 1:
        raise AssertionError("Messages tool loop must preserve exactly one user tool_result")
    tool_use, result = tool_uses[0], results[0]
    if tool_use.get("id") != "call_mock_1" or result.get("tool_use_id") != tool_use.get("id"):
        raise AssertionError("Messages tool_result lost matching tool_use_id")
    if result.get("is_error") is not True:
        raise AssertionError("Messages tool_result lost is_error=true")


def assert_messages_json(
    raw: str, model: str, label: str, stop_reason: str, headers: dict[str, str],
) -> dict[str, Any]:
    assert_content_type(headers, False, label)
    payload = json.loads(raw)
    if payload.get("type") != "message" or payload.get("role") != "assistant":
        raise AssertionError(f"{label}: invalid Messages response envelope")
    if payload.get("model") != model or payload.get("stop_reason") != stop_reason:
        raise AssertionError(f"{label}: Messages response model or stop_reason mismatch")
    if payload.get("usage") != {"input_tokens": 20, "output_tokens": 8}:
        raise AssertionError(f"{label}: Messages usage mismatch")
    if not payload.get("content"):
        raise AssertionError(f"{label}: Messages response has no content blocks")
    return payload


def assert_messages_text_stream(
    raw: str, model: str, label: str, headers: dict[str, str],
) -> dict[str, Any]:
    assert_content_type(headers, True, label)
    events = parse_messages_sse(raw)
    if any(event.get("type") == "error" for event in events):
        raise AssertionError(f"{label}: Messages stream contained an error event")
    events = [event for event in events if event.get("type") != "ping"]
    if len(events) < 6:
        raise AssertionError(f"{label}: incomplete or out-of-order Messages text stream")
    if [event.get("type") for event in events[:2]] != ["message_start", "content_block_start"]:
        raise AssertionError(f"{label}: incomplete or out-of-order Messages text stream")
    if [event.get("type") for event in events[-3:]] != ["content_block_stop", "message_delta", "message_stop"]:
        raise AssertionError(f"{label}: incomplete or out-of-order Messages text stream")
    block_deltas = events[2:-3]
    if any(event.get("type") != "content_block_delta" for event in block_deltas):
        raise AssertionError(f"{label}: incomplete or out-of-order Messages text stream")
    start, block_start = events[:2]
    block_stop, message_delta, _stop = events[-3:]
    if start.get("message", {}).get("model") != model:
        raise AssertionError(f"{label}: stream model mismatch")
    if start.get("message", {}).get("usage") != {"input_tokens": 20, "output_tokens": 0}:
        raise AssertionError(f"{label}: invalid message_start usage")
    if block_start.get("index") != 0 or block_start.get("content_block") != {"type": "text", "text": ""}:
        raise AssertionError(f"{label}: invalid text content_block_start")
    if block_stop.get("index") != 0:
        raise AssertionError(f"{label}: invalid text content_block_stop")
    text_parts = []
    for block_delta in block_deltas:
        delta = block_delta.get("delta") or {}
        if block_delta.get("index") != 0 or delta.get("type") != "text_delta" or not isinstance(delta.get("text"), str):
            raise AssertionError(f"{label}: invalid text content_block_delta")
        text_parts.append(delta["text"])
    text = "".join(text_parts)
    if not text.strip():
        raise AssertionError(f"{label}: Messages text stream has no non-empty content")
    if message_delta.get("delta", {}).get("stop_reason") != "end_turn" or message_delta.get("usage", {}).get("output_tokens") != 8:
        raise AssertionError(f"{label}: Messages stream termination or usage mismatch")
    return {"content": text, "done": True}


def run_messages_checks(port: int, mock_log: Path) -> dict[str, Any]:
    def request(
        label: str, body: dict[str, Any], provider_model: str,
        logical_model: str, decision: str, stop_reason: str,
        stream: bool = False, session_headers: dict[str, str] | None = None,
    ) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
        before = len(read_records(mock_log))
        status, headers, raw = post_messages(port, body, session_headers)
        if status != 200:
            raise AssertionError(f"{label}: HTTP {status}")
        if stream:
            payload = assert_messages_text_stream(raw, provider_model, label, headers)
        else:
            payload = assert_messages_json(raw, provider_model, label, stop_reason, headers)
        if headers.get("x-vsr-selected-model") != logical_model or headers.get("x-vsr-selected-decision") != decision:
            raise AssertionError(f"{label}: selected an unexpected route")
        records = read_records(mock_log)
        if len(records) != before + 1:
            raise AssertionError(f"{label}: did not reach the mock exactly once")
        record = records[-1]
        assert_messages_backend(record, provider_model, label)
        return payload, headers, record

    translation = [{"role": "user", "content": "Translate this sentence into English: 今天天气很好。"}]
    step5_alias, step5_headers, _ = request(
        "Messages Step 5 explicit alias",
        {"model": "step-5-explicit", "max_tokens": 64, "messages": translation},
        "mock-step-5", "step5", "step5-static", "end_turn",
    )
    if step5_alias["content"][0].get("text", "").strip() == "":
        raise AssertionError("Messages Step 5 explicit alias requires non-empty text")
    flash_alias, flash_headers, _ = request(
        "Messages Flash explicit alias",
        {"model": "step-3.7-flash-explicit", "max_tokens": 64, "messages": [
            {"role": "user", "content": "Design the architecture for a distributed task queue."},
        ]},
        "mock-flash", "step37-flash", "flash-static", "end_turn",
    )
    if flash_alias["content"][0].get("text", "").strip() == "":
        raise AssertionError("Messages Flash explicit alias requires non-empty text")
    explicit_aliases = {
        "step-5-explicit": {
            "logical_model": step5_headers.get("x-vsr-selected-model"),
            "decision": step5_headers.get("x-vsr-selected-decision"),
            "provider_model": "mock-step-5",
        },
        "step-3.7-flash-explicit": {
            "logical_model": flash_headers.get("x-vsr-selected-model"),
            "decision": flash_headers.get("x-vsr-selected-decision"),
            "provider_model": "mock-flash",
        },
    }

    body = {"model": "step-router", "max_tokens": 64, "messages": translation}
    simple, simple_headers, _ = request(
        "Messages simple", body, "mock-flash", "step37-flash", "flash-simple", "end_turn",
    )
    if simple["content"][0].get("text", "").strip() == "":
        raise AssertionError("Messages simple response requires non-empty text")
    stream, _, _ = request(
        "Messages stream", {**body, "stream": True}, "mock-flash", "step37-flash", "flash-simple", "end_turn", stream=True,
    )

    tools = [{
        "name": "lookup", "description": "Look up a term",
        "input_schema": {"type": "object", "properties": {"term": {"type": "string"}}, "required": ["term"]},
    }]
    messages = [{"role": "user", "content": "Look up the cache documentation."}]
    first_body = {
        "model": "step-router", "max_tokens": 64, "messages": messages,
        "tools": tools, "tool_choice": {"type": "auto"},
    }
    session_headers = {"x-session-affinity": "messages-integration"}
    first, first_headers, first_record = request(
        "Messages tool first turn", first_body, "mock-step-5", "step5", "step5-default", "tool_use",
        session_headers=session_headers,
    )
    tool_use = first["content"][0]
    if tool_use.get("type") != "tool_use" or tool_use.get("id") != "call_mock_1":
        raise AssertionError("Messages tool first turn lost tool_use id")

    messages = messages + [{"role": "assistant", "content": first["content"]}, {
        "role": "user", "content": [{
            "type": "tool_result", "tool_use_id": "call_mock_1", "content": "not found", "is_error": True,
        }],
    }]
    second_body = {**first_body, "messages": messages}
    second, second_headers, second_record = request(
        "Messages tool second turn", second_body, "mock-step-5", "step5", "step5-tool-loop", "end_turn",
        session_headers=session_headers,
    )
    if second["content"][0].get("text") != "mock tool result received":
        raise AssertionError("Messages tool second turn failed to return final text")
    assert_messages_tool_error(second_record)
    if first_record.get("session_affinity") != "messages-integration" or second_record.get("session_affinity") != first_record.get("session_affinity"):
        raise AssertionError("Messages tool loop session affinity was not preserved")
    return {
        "simple_model": simple_headers.get("x-vsr-selected-model"),
        "explicit_aliases": explicit_aliases,
        "stream": stream,
        "tool_error_preserved": True,
        "tool_loop_decision": second_headers.get("x-vsr-selected-decision"),
        "tool_use_id": tool_use["id"],
        "session_affinity_stable": True,
        "requests": 6,
    }


def assert_content_type(headers: dict[str, str], stream: bool, label: str) -> None:
    expected = "text/event-stream" if stream else "application/json"
    actual = headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if actual != expected:
        raise AssertionError(f"{label}: Content-Type {actual!r} != {expected!r}")


def assert_mock_include_usage(record: dict[str, Any], label: str) -> None:
    stream_options = record.get("body", {}).get("stream_options")
    if not isinstance(stream_options, dict) or stream_options.get("include_usage") is not True:
        raise AssertionError(f"{label}: mock did not receive stream_options.include_usage=true")


def parse_sse(raw: str) -> tuple[list[dict[str, Any]], bool]:
    chunks = []
    done = False
    for line in raw.splitlines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            continue
        if data:
            if done:
                raise AssertionError("SSE data event after [DONE]")
            chunks.append(json.loads(data))
    return chunks, done


def summarize_response(raw: str, stream: bool) -> dict[str, Any]:
    if not stream:
        payload = json.loads(raw)
        choice = (payload.get("choices") or [{}])[0]
        return {
            "model": payload.get("model"),
            "message": choice.get("message") or {},
            "finish_reason": choice.get("finish_reason"),
            "usage": payload.get("usage") or {},
            "content": (choice.get("message") or {}).get("content"),
            "done": True,
            "error": "error" in payload,
            "reasoning": False,
        }
    chunks, done = parse_sse(raw)
    model = ""
    usage: dict[str, Any] = {}
    reasoning = False
    error = False
    choice_states: dict[int, dict[str, Any]] = {}
    for chunk in chunks:
        model = chunk.get("model") or model
        if "error" in chunk:
            error = True
        if chunk.get("usage"):
            usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            choice_index = choice.get("index", 0)
            if not isinstance(choice_index, int):
                choice_index = 0
            state = choice_states.setdefault(choice_index, {
                "role": "assistant",
                "content": "",
                "finish_reason": "",
                "tool_calls": {},
            })
            delta = choice.get("delta") or {}
            if isinstance(delta.get("role"), str):
                state["role"] = delta["role"]
            if delta.get("reasoning") or delta.get("reasoning_content"):
                reasoning = True
            if isinstance(delta.get("content"), str):
                state["content"] += delta["content"]
            state["finish_reason"] = choice.get("finish_reason") or state["finish_reason"]
            for position, fragment in enumerate(delta.get("tool_calls") or []):
                if not isinstance(fragment, dict):
                    continue
                tool_index = fragment.get("index", position)
                if not isinstance(tool_index, int):
                    tool_index = position
                tool_call = state["tool_calls"].setdefault(tool_index, {
                    "id": "",
                    "type": "",
                    "function": {"name": "", "arguments": ""},
                })
                for key in ("id", "type"):
                    if isinstance(fragment.get(key), str):
                        tool_call[key] += fragment[key]
                function = fragment.get("function")
                if isinstance(function, dict):
                    for key in ("name", "arguments"):
                        if isinstance(function.get(key), str):
                            tool_call["function"][key] += function[key]
    choices = []
    for choice_index in sorted(choice_states):
        state = choice_states[choice_index]
        message = {"role": state["role"], "content": state["content"]}
        tool_calls = [state["tool_calls"][index] for index in sorted(state["tool_calls"])]
        if tool_calls:
            message["tool_calls"] = tool_calls
        choices.append({
            "index": choice_index,
            "message": message,
            "finish_reason": state["finish_reason"],
        })
    if choices:
        message = choices[0]["message"]
        content = message["content"]
        finish = choices[0]["finish_reason"]
    else:
        message = {"role": "assistant", "content": ""}
        content = ""
        finish = ""
    return {
        "model": model,
        "message": message,
        "finish_reason": finish,
        "usage": usage,
        "content": content,
        "done": done,
        "error": error,
        "reasoning": reasoning,
        "choices": choices,
    }


def read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def assert_cache_mock_coverage(result: dict[str, Any]) -> dict[str, Any]:
    expected_groups = list("ABCDEFG")
    expected_requests = 28
    if result.get("status") != "completed_mock":
        raise AssertionError(f"cache mock status: {result.get('status')!r}")
    if any(result.get(key) != expected_requests for key in ("planned", "attempted", "successful")):
        raise AssertionError("cache mock must plan, attempt, and complete 28 requests")
    if result.get("failed") != 0 or result.get("summary", {}).get("completed") is not True:
        raise AssertionError("cache mock completion summary is incomplete")

    folder = Path(result["folder"])
    metadata = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if metadata.get("run_type") != "mock":
        raise AssertionError("cache run is not marked as mock")
    if metadata.get("groups") != expected_groups:
        raise AssertionError(f"cache groups: {metadata.get('groups')!r}")
    if metadata.get("planned_requests") != expected_requests or metadata.get("status") != "completed_mock":
        raise AssertionError("cache metadata does not describe 28 completed mock requests")
    if metadata.get("attempted") != expected_requests or metadata.get("successful") != expected_requests:
        raise AssertionError("cache metadata request counts do not match 28 completed requests")
    if metadata.get("failed") != 0 or metadata.get("completed") is not True:
        raise AssertionError("cache metadata completion state is incomplete")

    rows = read_records(folder / "turns.jsonl")
    expected_slots = sorted(
        (group, 0, turn)
        for group in expected_groups
        for turn in range(1, 5)
    )
    actual_slots = sorted(
        (row.get("group"), row.get("repeat"), row.get("turn"))
        for row in rows
    )
    if actual_slots != expected_slots:
        raise AssertionError("cache groups must contain exactly four turns for every A–G group")
    if not all(
        row.get("ok") is True
        and row.get("mock") is True
        and row.get("observed") is False
        and row.get("data_source") == "mock"
        for row in rows
    ):
        raise AssertionError("cache run contains unsuccessful, observed, or non-mock records")

    return {
        "scope": "python_offline_mock",
        "groups": expected_groups,
        "requests": expected_requests,
        "status": result["status"],
    }


def normalized_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = json.loads(json.dumps(messages, ensure_ascii=False))
    for message in normalized:
        if message.get("role") == "assistant" and message.get("content") is None:
            message.pop("content", None)
    return normalized


def case_messages(case: dict[str, Any]) -> list[dict[str, Any]]:
    messages = json.loads(json.dumps(case["messages"], ensure_ascii=False))
    padding = int(case.get("context_padding_chars", 0))
    if padding:
        messages[0]["content"] += "\n" + ("x" * padding)
    return messages


def assert_complete_usage(usage: dict[str, Any], label: str) -> None:
    expected = {
        "prompt_tokens": 20,
        "completion_tokens": 8,
        "total_tokens": 28,
    }
    for key, value in expected.items():
        if usage.get(key) != value:
            raise AssertionError(f"{label}: usage {key}={usage.get(key)} != {value}")
    if usage.get("prompt_tokens_details", {}).get("cached_tokens") != 12:
        raise AssertionError(f"{label}: cached_tokens missing or incorrect")
    if usage.get("completion_tokens_details", {}).get("reasoning_tokens") != 3:
        raise AssertionError(f"{label}: reasoning_tokens missing or incorrect")


def request_body(case: dict[str, Any], stream: bool = False) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": case["requested_model"],
        "messages": case_messages(case),
        "max_tokens": 64,
        "temperature": 0,
    }
    if case.get("optional_tools"):
        body["tools"] = case["optional_tools"]
    if case.get("reasoning_effort"):
        body["reasoning_effort"] = case["reasoning_effort"]
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
    return body


def assert_valid_tool_calls(tool_calls: Any, label: str) -> None:
    if not isinstance(tool_calls, list):
        raise AssertionError(f"{label}: tool calls must be a list")
    for position, tool_call in enumerate(tool_calls):
        prefix = f"{label}: tool call {position}"
        if not isinstance(tool_call, dict):
            raise AssertionError(f"{prefix} must be an object")
        tool_call_id = tool_call.get("id")
        if not isinstance(tool_call_id, str) or not tool_call_id.strip():
            raise AssertionError(f"{prefix} id (tool_call_id) must be a non-empty string")
        if tool_call.get("type") != "function":
            raise AssertionError(f"{prefix} type must be function")
        function = tool_call.get("function")
        if not isinstance(function, dict):
            raise AssertionError(f"{prefix} function must be an object")
        name = function.get("name")
        if not isinstance(name, str) or not name.strip():
            raise AssertionError(f"{prefix} function.name must be a non-empty string")
        arguments = function.get("arguments")
        if not isinstance(arguments, str):
            raise AssertionError(f"{prefix} function.arguments must be a JSON string")
        try:
            json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise AssertionError(f"{prefix} function.arguments must contain valid JSON") from exc


def run_case(port: int, case: dict[str, Any], mock_log: Path, stream: bool = False) -> dict[str, Any]:
    before = len(read_records(mock_log))
    status, headers, raw = post_chat(port, request_body(case, stream=stream))
    assert_content_type(headers, stream, case["case_id"])
    records = read_records(mock_log)
    if len(records) != before + 1:
        raise AssertionError(f"{case['case_id']}: expected one mock request, got {len(records) - before}")
    mock = records[-1]
    summary = summarize_response(raw, stream=stream)
    if status != 200:
        raise AssertionError(f"{case['case_id']}: HTTP {status}")
    if summary["error"]:
        response_kind = "SSE stream" if stream else "JSON response"
        raise AssertionError(f"{case['case_id']}: {response_kind} contained an explicit error")
    if headers.get("x-vsr-selected-model") != case["expected_logical_model"]:
        raise AssertionError(f"{case['case_id']}: selected model {headers.get('x-vsr-selected-model')} != {case['expected_logical_model']}")
    if headers.get("x-vsr-selected-decision") != case["expected_decision"]:
        raise AssertionError(f"{case['case_id']}: decision {headers.get('x-vsr-selected-decision')} != {case['expected_decision']}")
    if headers.get("x-vsr-response-path") != "upstream":
        raise AssertionError(f"{case['case_id']}: response path {headers.get('x-vsr-response-path')} != upstream")
    if mock["path"] != "/step_plan/v1/chat/completions":
        raise AssertionError(f"{case['case_id']}: mock path {mock['path']}")
    if mock["model"] != case["expected_provider_model"]:
        raise AssertionError(f"{case['case_id']}: mock model {mock['model']} != {case['expected_provider_model']}")
    if mock["body"].get("model") != case["expected_provider_model"]:
        raise AssertionError(f"{case['case_id']}: mock body model mismatch")
    if stream:
        assert_mock_include_usage(mock, case["case_id"])
    if not mock["authorization_present"]:
        raise AssertionError(f"{case['case_id']}: Authorization header missing")
    if mock["authorization_sha256"] != EXPECTED_AUTH_SHA256:
        raise AssertionError(f"{case['case_id']}: Authorization fingerprint mismatch")
    expected_messages = case_messages(case)
    if normalized_messages(mock["messages"]) != normalized_messages(expected_messages):
        raise AssertionError(f"{case['case_id']}: messages changed in transit: expected={expected_messages!r} actual={mock['messages']!r}")
    if case.get("optional_tools") and mock["tools"] != case["optional_tools"]:
        raise AssertionError(f"{case['case_id']}: tools changed in transit")
    if case.get("reasoning_effort"):
        if mock["reasoning_effort"] != case["reasoning_effort"]:
            raise AssertionError(f"{case['case_id']}: effort changed in transit")
    elif "reasoning_effort" in mock["body"]:
        raise AssertionError(f"{case['case_id']}: router injected reasoning_effort")
    if summary["model"] != case["expected_provider_model"]:
        raise AssertionError(f"{case['case_id']}: response model {summary['model']} != {case['expected_provider_model']}")
    if summary["finish_reason"] not in {"stop", "tool_calls"}:
        raise AssertionError(f"{case['case_id']}: invalid finish_reason {summary['finish_reason']}")
    message = summary["message"]
    tool_calls = message.get("tool_calls")
    if summary["finish_reason"] == "tool_calls" and (not isinstance(tool_calls, list) or not tool_calls):
        raise AssertionError(f"{case['case_id']}: tool_calls finish without tool_calls")
    if tool_calls is not None:
        assert_valid_tool_calls(tool_calls, case["case_id"])
    if summary["finish_reason"] == "stop":
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise AssertionError(f"{case['case_id']}: stop response requires non-empty content")
    assert_complete_usage(summary["usage"], case["case_id"])
    if stream and not summary["done"]:
        raise AssertionError(f"{case['case_id']}: missing [DONE]")
    return {
        "case_id": case["case_id"],
        "requested_model": case["requested_model"],
        "selected_model": headers.get("x-vsr-selected-model"),
        "decision": headers.get("x-vsr-selected-decision"),
        "provider_model": mock["model"],
        "effort": mock["reasoning_effort"],
        "finish_reason": summary["finish_reason"],
        "stream": stream,
    }


def run_tool_loop(port: int, mock_log: Path) -> dict[str, Any]:
    tools = [{
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look up a term",
            "parameters": {"type": "object", "properties": {"term": {"type": "string"}}, "required": ["term"]},
        },
    }]
    messages = [{"role": "user", "content": "Look up the cache documentation."}]
    first_body = {"model": "step-router", "messages": messages, "tools": tools, "tool_choice": "auto", "max_tokens": 64}
    before = len(read_records(mock_log))
    status, headers, raw = post_chat(port, first_body)
    assert_content_type(headers, False, "tool loop first turn")
    first_records = read_records(mock_log)
    if len(first_records) != before + 1:
        raise AssertionError("tool loop first turn did not reach mock once")
    first_mock = first_records[-1]
    first = summarize_response(raw, stream=False)
    if status != 200 or first["finish_reason"] != "tool_calls":
        raise AssertionError("tool loop first turn did not return tool_calls")
    if first["message"].get("role") != "assistant":
        raise AssertionError("tool loop first turn assistant role mismatch")
    if headers.get("x-vsr-selected-model") != "step5" or headers.get("x-vsr-selected-decision") != "step5-default":
        raise AssertionError("tool loop first turn selected an unexpected route")
    if first_mock["model"] != "mock-step-5" or first_mock["path"] != "/step_plan/v1/chat/completions":
        raise AssertionError("tool loop first turn used an unexpected backend")
    if not first_mock.get("authorization_present") or first_mock["authorization_sha256"] != EXPECTED_AUTH_SHA256:
        raise AssertionError("tool loop first turn Authorization fingerprint mismatch")
    if first_mock["tools"] != tools or first_mock["tool_choice"] != "auto" or normalized_messages(first_mock["messages"]) != normalized_messages(messages):
        raise AssertionError("tool loop first turn changed request fields")
    assert_complete_usage(first["usage"], "tool loop first turn")
    tool_calls = first["message"].get("tool_calls") or []
    if not isinstance(tool_calls, list) or len(tool_calls) != 1:
        raise AssertionError(f"tool loop expected exactly one tool call, got {len(tool_calls)}")
    tool_call = tool_calls[0]
    if not isinstance(tool_call, dict) or tool_call.get("type") != "function":
        raise AssertionError("tool call type must be function")
    function = tool_call.get("function")
    if not isinstance(function, dict):
        raise AssertionError("tool call function missing or malformed")
    if tool_call.get("id") != "call_mock_1":
        raise AssertionError("tool loop lost tool_call id")
    if function != {"name": "lookup", "arguments": '{"term":"mock"}'}:
        raise AssertionError("tool loop changed tool call function")
    messages = messages + [first["message"], {"role": "tool", "tool_call_id": "call_mock_1", "content": "found"}]
    second_body = {"model": "step-router", "messages": messages, "tools": tools, "tool_choice": "auto", "max_tokens": 64}
    before = len(read_records(mock_log))
    status, headers, raw = post_chat(port, second_body)
    assert_content_type(headers, False, "tool loop second turn")
    records = read_records(mock_log)
    if len(records) != before + 1:
        raise AssertionError("tool loop second turn did not reach mock once")
    mock = records[-1]
    second = summarize_response(raw, stream=False)
    if status != 200 or second["finish_reason"] != "stop" or second["content"] != "mock tool result received":
        raise AssertionError("tool loop final turn failed")
    if second["message"].get("role") != "assistant":
        raise AssertionError("tool loop second turn assistant role mismatch")
    mock_body = mock.get("body") or {}
    if mock.get("model") != "mock-step-5" or mock_body.get("model") != "mock-step-5":
        raise AssertionError("tool loop second turn backend model mismatch")
    if mock.get("path") != "/step_plan/v1/chat/completions":
        raise AssertionError("tool loop second turn backend path mismatch")
    if not mock.get("authorization_present") or mock.get("authorization_sha256") != EXPECTED_AUTH_SHA256:
        raise AssertionError("tool loop second turn Authorization fingerprint mismatch")
    if second.get("model") != "mock-step-5":
        raise AssertionError("tool loop second turn response model mismatch")
    assert_complete_usage(second["usage"], "tool loop second turn")
    if normalized_messages(mock["messages"]) != normalized_messages(messages) or mock["tools"] != tools or mock["tool_choice"] != "auto":
        raise AssertionError("tool loop changed messages, tools, or tool_choice")
    if headers.get("x-vsr-selected-model") != "step5" or headers.get("x-vsr-selected-decision") != "step5-tool-loop":
        raise AssertionError("tool loop continuation was not held on Step 5")
    return {
        "first_finish_reason": first["finish_reason"],
        "second_finish_reason": second["finish_reason"],
        "tool_call_id": tool_calls[0]["id"],
        "arguments": tool_calls[0]["function"]["arguments"],
        "second_decision": headers.get("x-vsr-selected-decision"),
    }


def run_stream_checks(port: int, cases: list[dict[str, Any]], mock_log: Path) -> dict[str, Any]:
    normal = next(case for case in cases if case["case_id"] == "zh-translate")
    row = run_case(port, normal, mock_log, stream=True)
    _, headers, raw = post_chat(port, request_body(normal, stream=True))
    assert_content_type(headers, True, "SSE reasoning aliases")
    assert_mock_include_usage(read_records(mock_log)[-1], "SSE reasoning aliases")
    if '"reasoning"' not in raw or '"reasoning_content"' not in raw:
        raise AssertionError("SSE reasoning aliases missing")
    if '"error"' in raw:
        raise AssertionError("normal SSE stream contained an error event")
    terminal = parse_sse(raw)[0][-1]
    if terminal.get("usage", {}).get("completion_tokens_details", {}).get("reasoning_tokens") != 3:
        raise AssertionError("SSE reasoning tokens missing")
    error_case = {
        "case_id": "mock-error", "category": "sse_error",
        "messages": [{"role": "user", "content": "[MOCK_ERROR]"}],
        "requested_model": "step-router", "expected_logical_model": "step5",
        "expected_provider_model": "mock-step-5", "expected_decision": "step5-default",
        "rationale": "mock error event",
    }
    before = len(read_records(mock_log))
    _, headers, error_raw = post_chat(port, request_body(error_case, stream=True))
    assert_content_type(headers, True, "SSE error event")
    if len(read_records(mock_log)) != before + 1:
        raise AssertionError("mock error request did not reach backend once")
    assert_mock_include_usage(read_records(mock_log)[-1], "SSE error event")
    if '"error"' not in error_raw:
        raise AssertionError(f"SSE error event missing: {error_raw!r}")
    return {"normal_stream": row, "error_event": True, "reasoning_aliases": True, "reasoning_tokens": 3}


def main(profile: str = "openai") -> int:
    if profile not in {"openai", "messages"}:
        raise ValueError("profile must be openai or messages")
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        print("Docker daemon unavailable", file=sys.stderr)
        return 2
    run_id = uuid.uuid4().hex
    container_name = f"step-router-mock-{run_id[:12]}"
    mock_port = free_port()
    router_port = free_port()
    mock = None
    try:
        with tempfile.TemporaryDirectory(prefix="step-router-integration-") as tmp:
            temp = Path(tmp)
            config_dir = temp / "config"
            results_dir = temp / "results"
            config_dir.mkdir()
            results_dir.mkdir()
            mock_log = results_dir / "mock-requests.jsonl"
            mock = subprocess.Popen(
                [sys.executable, str(ROOT / "scripts" / "mock_step_plan.py"), "--port", str(mock_port), "--record", str(mock_log)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            container_started = False
            cleanup_ok = True
            try:
                wait_http(f"http://127.0.0.1:{mock_port}/health", 15)
                env = {
                    "STEP_PLAN_BASE_URL": f"http://host.docker.internal:{mock_port}/step_plan/v1",
                    "STEP_PLAN_PROTOCOL": "http",
                    "STEP_PLAN_API_KEY": "validation-only",
                    "STEP5_MODEL_ID": "mock-step-5",
                    "STEP37_FLASH_MODEL_ID": "mock-flash",
                    "STEPTHESIS_ROUTER_BASE_URL": f"http://127.0.0.1:{router_port}/v1",
                }
                rendered = router.render_config(
                    ROOT / "config" / "router.yaml", config_dir / "router.runtime.yaml", env, profile=profile,
                )
                router.validate_rendered_backends(rendered, env["STEP_PLAN_BASE_URL"])
                rendered_text = rendered.read_text(encoding="utf-8")
                if "debug: any" in rendered_text:
                    raise AssertionError("production template enables debug: any")
                container_started = True
                if router.start_router(
                    env,
                    container_name,
                    config_dir=config_dir,
                    template_path=ROOT / "config" / "router.yaml",
                    host_port=router_port,
                    labels={OWNER_LABEL: run_id},
                    profile=profile,
                ) != 0:
                    raise AssertionError("router startup failed")
                wait_http(f"http://127.0.0.1:{router_port}/v1/models", 120)
                with urlopen(f"http://127.0.0.1:{router_port}/v1/models", timeout=5) as response:
                    models = {item["id"] for item in json.load(response)["data"]}
                expected_models = {
                    "step-router", "step-5-explicit", "step-3.7-flash-explicit",
                    "step-router-v2", "vllm-sr/auto", "stepthesis/step5", "stepthesis/step37-flash",
                }
                if not expected_models.issubset(models):
                    raise AssertionError(f"missing models: {expected_models - models}")
                messages_checks = None
                report = None
                matrix = None
                tool_loop = None
                stream_checks = None
                if profile == "messages":
                    messages_checks = run_messages_checks(router_port, mock_log)
                else:
                    direct_env = {
                        **env,
                        "STEP_PLAN_BASE_URL": f"http://127.0.0.1:{mock_port}/step_plan/v1",
                    }
                    report = verify.run_verification(
                        direct_env, results_dir / "mock-connectivity.json",
                        mode="both", selected="both", stream=True,
                    )
                    if not report["summary"]["passed"]:
                        raise AssertionError("mock connectivity verification failed")
                    cases = json.loads(FIXTURE.read_text(encoding="utf-8"))
                    matrix = [run_case(router_port, case, mock_log) for case in cases]
                    tool_loop = run_tool_loop(router_port, mock_log)
                    stream_checks = run_stream_checks(router_port, cases, mock_log)
                requests = read_records(mock_log)
                expected_path = "/step_plan/v1/messages" if profile == "messages" else "/step_plan/v1/chat/completions"
                if not requests or any(row["path"] != expected_path for row in requests):
                    raise AssertionError("Step Plan path was not preserved")
                if profile == "messages":
                    for record in requests:
                        assert_messages_auth(record, "Messages integration")
                else:
                    if not all(row["authorization_present"] for row in requests):
                        raise AssertionError("Authorization header missing")
                    if not all(row["authorization_sha256"] == EXPECTED_AUTH_SHA256 for row in requests):
                        raise AssertionError("Authorization fingerprint mismatch")
                if {row["model"] for row in requests} != {"mock-step-5", "mock-flash"}:
                    raise AssertionError("both models were not forwarded")
                cache_mock = None
                if profile == "openai":
                    cache_result = cache.run_experiment(
                        {}, results_dir / "mock-cache", context_tokens=128, mock=True,
                        run_id="integration-" + run_id[:8],
                        groups="A,B,C,D,E,F,G",
                    )
                    cache_mock = assert_cache_mock_coverage(cache_result)
                report_payload = {
                    "status": "passed",
                    "real_step_plan": False,
                    "run_id": run_id,
                    "container": container_name,
                    "router_image": router.IMAGE,
                    "profile": profile,
                    "models": sorted(expected_models),
                    "router_integration": {
                        "scope": "semantic_router_container_with_local_mock_upstream",
                        "mock_upstream_requests": len(requests),
                    },
                    "routing_cases": len(matrix) if matrix is not None else None,
                    "routing_matrix": matrix,
                    "tool_loop": tool_loop,
                    "stream_checks": stream_checks,
                    "messages_checks": messages_checks,
                    "connectivity": report["summary"] if report is not None else None,
                    "cache_mock": cache_mock,
                }
            finally:
                try:
                    if container_started:
                        cleanup_ok = router.cleanup_owned_container(container_name, OWNER_LABEL, run_id)
                finally:
                    if mock is not None:
                        try:
                            mock.terminate()
                        finally:
                            try:
                                mock.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                mock.kill()
                                mock.wait()
            if not cleanup_ok:
                raise AssertionError("router container cleanup failed")
            print(json.dumps(report_payload, ensure_ascii=False, indent=2))
            return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": type(exc).__name__, "detail": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["openai", "messages"], default="openai")
    raise SystemExit(main(parser.parse_args().profile))
