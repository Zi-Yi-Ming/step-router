from __future__ import annotations

import json
import argparse
import hashlib
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from step_router import cache, router, verify
from scripts.mock_step_plan import authorization_fingerprint

OWNER_LABEL = "step_router.integration"
FIXTURE = ROOT / "tests" / "fixtures" / "routing_cases.json"
DEV_FIXTURE = ROOT / "tests" / "fixtures" / "lightweight_dev_routing_cases.json"
R1_DEV_FIXTURE = ROOT / "tests" / "fixtures" / "lightweight_dev_r1_cases.json"
R5_DEV_FIXTURE = ROOT / "tests" / "fixtures" / "lightweight_dev_r5_cases.json"
PROVIDER_MODELS = {"step5": "mock-step-5", "step37-flash": "mock-flash"}
MOCK_PROVIDER_MODELS = frozenset(PROVIDER_MODELS.values())
MESSAGES_BASE_REQUEST_COUNT = 6
MESSAGES_EXPECTED_MATRIX_CASES = 100
MESSAGES_EXPECTED_POST_BUDGET = MESSAGES_BASE_REQUEST_COUNT + MESSAGES_EXPECTED_MATRIX_CASES
EXPECTED_MESSAGES_TOOL_INPUTS = {
    "read_file": {"path": "mock/note.txt"},
    "lookup": {"term": "mock"},
    "read": {"path": "note.txt"},
}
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


def run_messages_checks(
    port: int, mock_log: Path, ledger: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    def request(
        label: str, body: dict[str, Any], provider_model: str,
        logical_model: str, decision: str, stop_reason: str,
        stream: bool = False, session_headers: dict[str, str] | None = None,
    ) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
        before = len(read_records(mock_log))
        entry: dict[str, Any] = {
            "stage": "base_messages",
            "label": label,
            "mock_requests_before": before,
            "expected_logical_model": logical_model,
            "expected_decision": decision,
            "expected_provider_model": provider_model,
        }
        if ledger is not None:
            ledger.append(entry)
        try:
            status, headers, raw = post_messages(port, body, session_headers)
            entry["http_status"] = status
            if status != 200:
                raise AssertionError(f"{label}: HTTP {status}")
            if stream:
                payload = assert_messages_text_stream(raw, provider_model, label, headers)
            else:
                payload = assert_messages_json(raw, provider_model, label, stop_reason, headers)
            if headers.get("x-vsr-selected-model") != logical_model or headers.get("x-vsr-selected-decision") != decision:
                raise AssertionError(f"{label}: selected an unexpected route")
            records = read_records(mock_log)
            entry["mock_requests_after"] = len(records)
            entry["mock_requests_delta"] = len(records) - before
            if len(records) != before + 1:
                raise AssertionError(f"{label}: did not reach the mock exactly once")
            record = records[before]
            record_body = record.get("body") if isinstance(record.get("body"), dict) else {}
            entry["provider_model"] = record.get("model")
            entry["body_model"] = record_body.get("model")
            entry["path"] = record.get("path")
            entry["x_api_key_present"] = bool(record.get("x_api_key_present"))
            entry["x_api_key_fingerprint_match"] = record.get("x_api_key_sha256") == EXPECTED_API_KEY_SHA256
            entry["authorization_present"] = bool(record.get("authorization_present"))
            entry["authorization_fingerprint_match"] = record.get("authorization_sha256") == EXPECTED_AUTH_SHA256
            assert_messages_backend(record, provider_model, label)
            entry["status"] = "PASS"
            return payload, headers, record
        except Exception as exc:
            entry["status"] = "FAIL"
            entry["error_type"] = type(exc).__name__
            entry["error"] = str(exc)
            if "mock_requests_after" not in entry:
                try:
                    records = read_records(mock_log)
                    entry["mock_requests_after"] = len(records)
                    entry["mock_requests_delta"] = len(records) - before
                except Exception as read_exc:
                    entry["mock_log_error"] = f"{type(read_exc).__name__}: {read_exc}"
            raise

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


def normalized_dev_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # No protocol normalization evidence justifies dropping empty user
    # messages; keep the same strict normalization as the baseline checks.
    return normalized_messages(messages)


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


def _tool_schema_from_declaration(tool: dict[str, Any]) -> Any:
    if isinstance(tool.get("input_schema"), dict):
        return tool["input_schema"]
    function = tool.get("function")
    if isinstance(function, dict):
        return function.get("parameters")
    return None


def _declared_tool_schemas(body: dict[str, Any]) -> dict[str, Any]:
    tools = body.get("tools")
    if not isinstance(tools, list):
        return {}
    declared: dict[str, Any] = {}
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        name = tool.get("name")
        if not isinstance(name, str):
            function = tool.get("function")
            name = function.get("name") if isinstance(function, dict) else None
        if isinstance(name, str) and name:
            declared[name] = _tool_schema_from_declaration(tool)
    return declared


def _validate_tool_input_schema(input_obj: dict[str, Any], schema: Any, label: str, tool_name: str) -> None:
    if not isinstance(schema, dict):
        raise AssertionError(f"{label}: declared tool {tool_name!r} input_schema is missing")
    schema_type = schema.get("type")
    if schema_type not in (None, "object"):
        raise AssertionError(f"{label}: declared tool {tool_name!r} input_schema is not an object schema")
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        raise AssertionError(f"{label}: declared tool {tool_name!r} input_schema properties are invalid")
    required = schema.get("required", [])
    if not isinstance(required, list) or any(not isinstance(item, str) for item in required):
        raise AssertionError(f"{label}: declared tool {tool_name!r} input_schema required list is invalid")
    for field in required:
        if field not in input_obj:
            raise AssertionError(f"{label}: tool input is missing required field {field!r} for {tool_name!r}")
    for field, value in input_obj.items():
        if field not in properties:
            raise AssertionError(f"{label}: tool input has unexpected field {field!r} for {tool_name!r}")
        property_schema = properties[field]
        if isinstance(property_schema, dict) and "type" in property_schema:
            expected_type = property_schema["type"]
            checker = _JSON_TYPE_CHECKS.get(expected_type) if isinstance(expected_type, str) else None
            if checker is None or not checker(value):
                raise AssertionError(f"{label}: tool input field {field!r} type mismatch for {tool_name!r}")


def assert_valid_tool_calls(
    tool_calls: Any, label: str, upstream_body: dict[str, Any] | None = None,
) -> None:
    if not isinstance(tool_calls, list):
        raise AssertionError(f"{label}: tool calls must be a list")
    declared = _declared_tool_schemas(upstream_body) if isinstance(upstream_body, dict) else None
    if declared is not None and not declared and tool_calls:
        raise AssertionError(f"{label}: tool call returned without declared tools")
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
        parsed = _parse_tool_arguments(arguments, prefix)
        if declared is not None:
            if name not in declared:
                raise AssertionError(f"{prefix} references undeclared tool {name!r}")
            _validate_tool_input_schema(parsed, declared[name], prefix, name)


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
    if mock.get("tools") != case.get("optional_tools"):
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
        upstream_body = mock.get("body") if isinstance(mock.get("body"), dict) else None
        assert_valid_tool_calls(tool_calls, case["case_id"], upstream_body)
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


def load_dev_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for group, path in (
        ("original", DEV_FIXTURE), ("r1", R1_DEV_FIXTURE), ("r5", R5_DEV_FIXTURE),
    ):
        if not path.is_file():
            raise AssertionError(f"dev fixture is missing: {path.name}")
        for case in json.loads(path.read_text(encoding="utf-8")):
            item = dict(case)
            item.setdefault("group", group)
            cases.append(item)
    return cases


def dev_request_body(case: dict[str, Any]) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": case["requested_model"],
        "messages": case_messages(case),
        "max_tokens": 64,
        "temperature": 0,
    }
    if case.get("optional_tools"):
        body["tools"] = case["optional_tools"]
    return body


def _require_non_empty_str(value: Any, message: str) -> str:
    if not isinstance(value, str) or not value:
        raise AssertionError(message)
    return value


def _parse_tool_arguments(arguments: Any, label: str) -> dict[str, Any]:
    if not isinstance(arguments, str):
        raise AssertionError(f"{label}: tool call arguments must be a JSON string")
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError as exc:
        raise AssertionError(f"{label}: tool call arguments must be valid JSON") from exc
    if not isinstance(parsed, dict):
        raise AssertionError(f"{label}: tool call arguments must be a JSON object")
    return parsed


def dev_messages_body(case: dict[str, Any]) -> dict[str, Any]:
    label = case["case_id"]
    requested_model = _require_non_empty_str(
        case.get("requested_model"), f"{label}: requested_model must be a non-empty string",
    )
    tool_result_is_error = case.get("tool_result_is_error", False)
    if not isinstance(tool_result_is_error, bool):
        raise AssertionError(f"{label}: tool_result_is_error must be a boolean")
    converted: list[dict[str, Any]] = []
    pending_tool_use: list[str] = []
    seen_tool_use_ids: set[str] = set()

    def append_user_text(text: str) -> None:
        if converted and converted[-1]["role"] == "user":
            previous = converted[-1]["content"]
            if isinstance(previous, list):
                previous.append({"type": "text", "text": text})
            else:
                converted[-1]["content"] = [
                    {"type": "text", "text": previous},
                    {"type": "text", "text": text},
                ]
            return
        converted.append({"role": "user", "content": text})

    for message in case_messages(case):
        if not isinstance(message, dict):
            raise AssertionError(f"{label}: fixture messages must be mappings")
        role = message.get("role")
        if role == "user":
            if pending_tool_use:
                raise AssertionError(f"{label}: user message before tool results answered pending tool calls")
            content = message.get("content")
            if not isinstance(content, str) or not content:
                raise AssertionError(f"{label}: empty user turn is not convertible to Messages")
            append_user_text(content)
        elif role == "assistant":
            if pending_tool_use:
                raise AssertionError(f"{label}: assistant message before tool results answered pending tool calls")
            content = message.get("content")
            if content is not None and not isinstance(content, str):
                raise AssertionError(f"{label}: assistant content must be a string or null")
            tool_calls = message.get("tool_calls")
            if tool_calls is not None and (not isinstance(tool_calls, list) or not tool_calls):
                raise AssertionError(f"{label}: assistant tool_calls must be a non-empty list")
            blocks: list[dict[str, Any]] = []
            if isinstance(content, str) and content:
                blocks.append({"type": "text", "text": content})
            if tool_calls:
                for call in tool_calls:
                    if not isinstance(call, dict):
                        raise AssertionError(f"{label}: tool call must be a mapping")
                    call_id = _require_non_empty_str(
                        call.get("id"), f"{label}: tool call id must be a non-empty string",
                    )
                    if call_id in seen_tool_use_ids:
                        raise AssertionError(f"{label}: duplicate tool call id {call_id!r}")
                    function = call.get("function")
                    if not isinstance(function, dict):
                        raise AssertionError(f"{label}: tool call function must be a mapping")
                    name = _require_non_empty_str(
                        function.get("name"), f"{label}: tool call name must be a non-empty string",
                    )
                    arguments = _parse_tool_arguments(function.get("arguments"), f"{label}: tool call {call_id!r}")
                    blocks.append({"type": "tool_use", "id": call_id, "name": name, "input": arguments})
                    pending_tool_use.append(call_id)
                    seen_tool_use_ids.add(call_id)
            if not blocks:
                raise AssertionError(f"{label}: assistant message has no text or tool call content")
            if tool_calls:
                converted.append({"role": "assistant", "content": blocks})
            else:
                converted.append({"role": "assistant", "content": content})
        elif role == "tool":
            if not pending_tool_use:
                raise AssertionError(f"{label}: tool result without a pending assistant tool call")
            call_id = _require_non_empty_str(
                message.get("tool_call_id"), f"{label}: tool_call_id must be a non-empty string",
            )
            if call_id not in pending_tool_use:
                raise AssertionError(f"{label}: tool result references unknown or already answered call {call_id!r}")
            content = message.get("content")
            if not isinstance(content, str) or not content:
                raise AssertionError(f"{label}: tool result content must be a non-empty string")
            block: dict[str, Any] = {"type": "tool_result", "tool_use_id": call_id, "content": content}
            if tool_result_is_error:
                block["is_error"] = True
            pending_tool_use.remove(call_id)
            if (
                converted
                and converted[-1]["role"] == "user"
                and isinstance(converted[-1]["content"], list)
                and all(item.get("type") == "tool_result" for item in converted[-1]["content"])
            ):
                converted[-1]["content"].append(block)
            else:
                converted.append({"role": "user", "content": [block]})
        else:
            raise AssertionError(f"{label}: unsupported role {role!r}")
    if pending_tool_use:
        raise AssertionError(f"{label}: unanswered tool calls are not convertible to Messages: {', '.join(pending_tool_use)}")
    body: dict[str, Any] = {"model": requested_model, "max_tokens": 64, "messages": converted}
    optional_tools = case.get("optional_tools")
    if optional_tools is not None:
        if not isinstance(optional_tools, list) or not optional_tools:
            raise AssertionError(f"{label}: optional_tools must be a non-empty list")
        tools = []
        for tool in optional_tools:
            if not isinstance(tool, dict) or not isinstance(tool.get("function"), dict):
                raise AssertionError(f"{label}: optional tool must contain a function mapping")
            function = tool["function"]
            name = _require_non_empty_str(function.get("name"), f"{label}: tool name must be a non-empty string")
            description = function.get("description", "")
            if not isinstance(description, str):
                raise AssertionError(f"{label}: tool description must be a string")
            parameters = function.get("parameters")
            if not isinstance(parameters, dict):
                raise AssertionError(f"{label}: tool parameters must be a mapping")
            tools.append({"name": name, "description": description, "input_schema": parameters})
        body["tools"] = tools
    return body


def policy_expectation(case: dict[str, Any], policy: str) -> dict[str, Any]:
    return case["candidate" if policy == "lightweight-dev" else "baseline"]


def dev_cases_for_protocol(cases: list[dict[str, Any]], protocol: str) -> list[dict[str, Any]]:
    return [
        case for case in cases
        if protocol in (case.get("protocols") or ["openai", "messages"])
    ]


def _got_text_block(block: Any, where: str) -> str:
    if not isinstance(block, dict) or block.get("type") != "text":
        raise AssertionError(f"{where} must be a text block")
    if set(block) != {"type", "text"}:
        raise AssertionError(f"{where} text block fields changed in transit")
    text = block.get("text")
    if not isinstance(text, str):
        raise AssertionError(f"{where} text must be a string")
    return text


def _assert_text_content_equal(want: str, got: Any, where: str) -> None:
    if isinstance(got, str):
        if got != want:
            raise AssertionError(f"{where} text changed in transit")
        return
    if not isinstance(got, list) or len(got) != 1:
        raise AssertionError(f"{where} must be a string or a single text block")
    if _got_text_block(got[0], where) != want:
        raise AssertionError(f"{where} text changed in transit")


def _assert_text_blocks_equal(want: list[Any], got: Any, where: str) -> None:
    if not isinstance(got, list) or len(got) != len(want):
        raise AssertionError(f"{where} text block count changed in transit")
    for index, (want_block, got_block) in enumerate(zip(want, got)):
        block_where = f"{where} block {index}"
        if (
            not isinstance(want_block, dict)
            or set(want_block) != {"type", "text"}
            or want_block.get("type") != "text"
            or not isinstance(want_block.get("text"), str)
        ):
            raise AssertionError(f"{block_where} expected text block is invalid")
        if _got_text_block(got_block, block_where) != want_block["text"]:
            raise AssertionError(f"{block_where} text changed in transit")


def _assert_is_error_equal(want_block: dict[str, Any], got_block: dict[str, Any], where: str) -> None:
    want_present = "is_error" in want_block
    want_value = want_block.get("is_error")
    if want_present and not isinstance(want_value, bool):
        raise AssertionError(f"{where} expected is_error must be a boolean")
    got_present = "is_error" in got_block
    got_value = got_block.get("is_error")
    if got_present and not isinstance(got_value, bool):
        raise AssertionError(f"{where} is_error must be a boolean")
    if want_present and want_value is True:
        if not (got_present and got_value is True):
            raise AssertionError(f"{where} is_error changed in transit")
        return
    if got_present and got_value is not False:
        raise AssertionError(f"{where} is_error changed in transit")


def _assert_tool_result_block(want_block: dict[str, Any], got_block: dict[str, Any], where: str) -> None:
    allowed = {"type", "tool_use_id", "content", "is_error"}
    if not set(want_block).issubset(allowed) or not {"type", "tool_use_id", "content"}.issubset(want_block):
        raise AssertionError(f"{where} expected tool_result block is invalid")
    if not set(got_block).issubset(allowed) or not {"type", "tool_use_id", "content"}.issubset(got_block):
        raise AssertionError(f"{where} tool_result fields changed in transit")
    want_id = want_block.get("tool_use_id")
    got_id = got_block.get("tool_use_id")
    if not isinstance(want_id, str) or not want_id:
        raise AssertionError(f"{where} expected tool_use_id is invalid")
    if not isinstance(got_id, str) or got_id != want_id:
        raise AssertionError(f"{where} tool_use_id changed in transit")
    want_content = want_block.get("content")
    got_content = got_block.get("content")
    if isinstance(want_content, str):
        if not want_content:
            raise AssertionError(f"{where} expected tool_result content is empty")
        _assert_text_content_equal(want_content, got_content, f"{where} content")
    elif isinstance(want_content, list) and want_content:
        if any(not isinstance(block, dict) or block.get("type") != "text" for block in want_content):
            raise AssertionError(f"{where} expected tool_result content must contain text blocks")
        _assert_text_blocks_equal(want_content, got_content, f"{where} content")
    else:
        raise AssertionError(f"{where} expected tool_result content is invalid")
    _assert_is_error_equal(want_block, got_block, where)


def _assert_content_blocks_equal(want: Any, got: Any, where: str) -> None:
    if not isinstance(want, list) or not want:
        raise AssertionError(f"{where} expected content blocks must be a non-empty list")
    if (
        len(want) == 1
        and isinstance(want[0], dict)
        and set(want[0]) == {"type", "text"}
        and want[0].get("type") == "text"
        and isinstance(want[0].get("text"), str)
        and isinstance(got, str)
    ):
        if got != want[0]["text"]:
            raise AssertionError(f"{where} text changed in transit")
        return
    if not isinstance(got, list):
        raise AssertionError(f"{where} content blocks changed in transit")
    if len(got) != len(want):
        raise AssertionError(f"{where} block count changed in transit")
    for index, (want_block, got_block) in enumerate(zip(want, got)):
        block_where = f"{where} block {index}"
        if not isinstance(want_block, dict) or not isinstance(want_block.get("type"), str):
            raise AssertionError(f"{block_where} expected block is invalid")
        if not isinstance(got_block, dict) or got_block.get("type") != want_block.get("type"):
            raise AssertionError(f"{block_where} type changed in transit")
        block_type = want_block["type"]
        if block_type == "text":
            if set(want_block) != {"type", "text"} or not isinstance(want_block.get("text"), str):
                raise AssertionError(f"{block_where} expected text block is invalid")
            if _got_text_block(got_block, block_where) != want_block["text"]:
                raise AssertionError(f"{block_where} text changed in transit")
        elif block_type == "tool_use":
            expected_fields = {"type", "id", "name", "input"}
            if set(want_block) != expected_fields:
                raise AssertionError(f"{block_where} expected tool_use block is invalid")
            if set(got_block) != expected_fields:
                raise AssertionError(f"{block_where} tool_use fields changed in transit")
            for key in ("id", "name"):
                want_value = want_block.get(key)
                got_value = got_block.get(key)
                if not isinstance(want_value, str) or not want_value:
                    raise AssertionError(f"{block_where} expected {key} is invalid")
                if not isinstance(got_value, str) or got_value != want_value:
                    raise AssertionError(f"{block_where} {key} changed in transit")
            want_input = want_block.get("input")
            got_input = got_block.get("input")
            if not isinstance(want_input, dict):
                raise AssertionError(f"{block_where} expected input is invalid")
            if not isinstance(got_input, dict) or got_input != want_input:
                raise AssertionError(f"{block_where} input changed in transit")
        elif block_type == "tool_result":
            _assert_tool_result_block(want_block, got_block, block_where)
        else:
            raise AssertionError(f"{block_where} has an unsupported block type")


def _assert_message_content_equal(want: Any, got: Any, where: str) -> None:
    if isinstance(want, str):
        if not want:
            raise AssertionError(f"{where} expected text content is empty")
        _assert_text_content_equal(want, got, where)
        return
    if isinstance(want, list):
        _assert_content_blocks_equal(want, got, where)
        return
    raise AssertionError(f"{where} expected content must be a string or block list")


def _validate_message_mapping(message: Any, where: str) -> None:
    if not isinstance(message, dict):
        raise AssertionError(f"{where} must be a mapping")
    if set(message) - {"role", "content"}:
        raise AssertionError(f"{where} has unexpected message fields")
    if not isinstance(message.get("role"), str) or not message.get("role"):
        raise AssertionError(f"{where} role changed in transit")
    if "content" not in message:
        raise AssertionError(f"{where} content is missing in transit")
    content = message.get("content")
    if isinstance(content, str):
        if not content:
            raise AssertionError(f"{where} content is empty")
        return
    if isinstance(content, list):
        if not content:
            raise AssertionError(f"{where} content blocks are empty")
        for index, block in enumerate(content):
            if not isinstance(block, dict) or not isinstance(block.get("type"), str):
                raise AssertionError(f"{where} block {index} is invalid")
        return
    raise AssertionError(f"{where} content must be a string or block list")


def _assert_message_equal_strict(want: Any, got: Any, where: str) -> None:
    if not isinstance(want, dict) or not isinstance(got, dict):
        raise AssertionError(f"{where} must be a mapping")
    if set(got) - {"role", "content"}:
        raise AssertionError(f"{where} has unexpected message fields")
    if got.get("role") != want.get("role"):
        raise AssertionError(f"{where} role changed in transit")
    if "content" not in got:
        raise AssertionError(f"{where} content is missing in transit")
    _validate_message_mapping(got, where)
    _assert_message_content_equal(want.get("content"), got.get("content"), where)


def _assistant_tool_use_ids(message: Any, where: str) -> list[str]:
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return []
    content = message.get("content")
    if not isinstance(content, list):
        return []
    ids: list[str] = []
    for index, block in enumerate(content):
        if isinstance(block, dict) and block.get("type") == "tool_use":
            call_id = block.get("id")
            if not isinstance(call_id, str) or not call_id:
                raise AssertionError(f"{where} block {index} expected tool_use id is invalid")
            ids.append(call_id)
    return ids


def _split_expected_user_message(message: Any, where: str) -> tuple[list[dict], list[dict]] | None:
    if not isinstance(message, dict) or message.get("role") != "user":
        return None
    content = message.get("content")
    if not isinstance(content, list):
        return None
    tool_results: list[dict] = []
    index = 0
    while index < len(content):
        block = content[index]
        if not isinstance(block, dict) or block.get("type") != "tool_result":
            break
        tool_results.append(block)
        index += 1
    if not tool_results:
        return None
    trailing_text = content[index:]
    if any(not isinstance(block, dict) or block.get("type") != "text" for block in trailing_text):
        raise AssertionError(f"{where} has an unsupported block after tool_result")
    for block_index, block in enumerate(tool_results):
        _assert_tool_result_block(block, block, f"{where} tool_result {block_index}")
    for block_index, block in enumerate(trailing_text):
        _got_text_block(block, f"{where} trailing text {block_index}")
    return tool_results, trailing_text


def _match_split_user_message(
    want_message: Any,
    got_messages: list[Any],
    gi: int,
    want_index: int,
    label: str,
    previous_assistant_ids: list[str],
) -> tuple[int, dict[str, Any]]:
    where = f"{label}: message {want_index}"
    parsed = _split_expected_user_message(want_message, where)
    if parsed is None:
        raise AssertionError(f"{where} is not eligible for tool_result split normalization")
    tool_results, trailing_text = parsed
    tr_ids = [block["tool_use_id"] for block in tool_results]
    if len(set(tr_ids)) != len(tr_ids):
        raise AssertionError(f"{where} has duplicate expected tool_use_id values")
    if not previous_assistant_ids or any(tid not in previous_assistant_ids for tid in tr_ids):
        raise AssertionError(f"{where} tool_result does not match the preceding assistant tool_use turn")
    consumed = 0
    split_info: dict[str, Any] = {
        "expected_index": want_index,
        "actual_indices": [],
        "tool_result_messages": 0,
        "trailing_text_messages": 0,
        "tool_result_ids": tr_ids,
    }
    for tr_index, want_block in enumerate(tool_results):
        actual_index = gi + consumed
        if actual_index >= len(got_messages):
            raise AssertionError(f"{label}: Messages history length changed in transit (missing tool_result message)")
        actual_message = got_messages[actual_index]
        msg_where = f"{label}: message {want_index} tool_result {tr_index} (actual message {actual_index})"
        _validate_message_mapping(actual_message, msg_where)
        if actual_message.get("role") != "user":
            raise AssertionError(f"{msg_where}: role changed in transit")
        content = actual_message.get("content")
        if not isinstance(content, list) or len(content) != 1:
            raise AssertionError(f"{msg_where}: expected one tool_result block")
        actual_block = content[0]
        if not isinstance(actual_block, dict) or actual_block.get("type") != "tool_result":
            raise AssertionError(f"{msg_where}: expected tool_result block")
        _assert_tool_result_block(want_block, actual_block, msg_where)
        split_info["actual_indices"].append(actual_index)
        consumed += 1
    split_info["tool_result_messages"] = consumed
    if trailing_text:
        want_text_index = 0
        while want_text_index < len(trailing_text):
            actual_index = gi + consumed
            if actual_index >= len(got_messages):
                raise AssertionError(f"{label}: Messages history length changed in transit (missing trailing user text)")
            actual_message = got_messages[actual_index]
            msg_where = f"{label}: message {want_index} trailing text (actual message {actual_index})"
            _validate_message_mapping(actual_message, msg_where)
            if actual_message.get("role") != "user":
                raise AssertionError(f"{msg_where}: role changed in transit")
            content = actual_message.get("content")
            if isinstance(content, str):
                actual_texts = [content]
            elif isinstance(content, list):
                actual_texts = []
                for block_index, block in enumerate(content):
                    if not isinstance(block, dict) or block.get("type") != "text":
                        raise AssertionError(f"{msg_where}: block {block_index} must be text")
                    actual_texts.append(_got_text_block(block, f"{msg_where}: block {block_index}"))
            else:
                raise AssertionError(f"{msg_where}: content must be a string or block list")
            for actual_text in actual_texts:
                if want_text_index >= len(trailing_text):
                    raise AssertionError(f"{msg_where}: unexpected trailing user text")
                want_block = trailing_text[want_text_index]
                if actual_text != want_block["text"]:
                    raise AssertionError(f"{msg_where}: trailing user text changed in transit")
                want_text_index += 1
            split_info["actual_indices"].append(actual_index)
            consumed += 1
            split_info["trailing_text_messages"] += 1
    return gi + consumed, split_info


def evaluate_messages_transit(
    record: dict[str, Any], expected_messages: list[dict[str, Any]], label: str,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": "semantic_mismatch",
        "strict_shape_equal": False,
        "equivalent_after_tool_result_split": False,
        "expected_message_count": len(expected_messages) if isinstance(expected_messages, list) else None,
        "actual_message_count": None,
        "expected_roles": None,
        "actual_roles": None,
        "split_messages": [],
        "strict_difference": None,
        "first_mismatch": None,
        "expected_summary": None,
        "actual_summary": None,
    }
    actual = record.get("messages") if isinstance(record, dict) else None
    if isinstance(actual, list):
        result["actual_message_count"] = len(actual)
        result["actual_roles"] = [
            message.get("role") if isinstance(message, dict) else type(message).__name__ for message in actual
        ]
    if isinstance(expected_messages, list):
        result["expected_roles"] = [
            message.get("role") if isinstance(message, dict) else type(message).__name__
            for message in expected_messages
        ]
    strict_error: str | None = None
    if not isinstance(expected_messages, list):
        strict_error = f"{label}: expected Messages history must be a list"
    elif not isinstance(actual, list):
        strict_error = f"{label}: Messages history is not a list"
    elif len(actual) != len(expected_messages):
        strict_error = f"{label}: Messages history length changed in transit"
    else:
        try:
            for index, (want, got) in enumerate(zip(expected_messages, actual)):
                _assert_message_equal_strict(want, got, f"{label}: message {index}")
            result.update(status="strict_shape_equal", strict_shape_equal=True)
            result["expected_summary"] = summarize_messages(expected_messages)
            result["actual_summary"] = summarize_messages(actual)
            return result
        except AssertionError as exc:
            strict_error = str(exc)
    result["strict_difference"] = strict_error
    try:
        if not isinstance(expected_messages, list) or not isinstance(actual, list):
            raise AssertionError(strict_error or f"{label}: Messages history shape changed in transit")
        split_messages: list[dict[str, Any]] = []
        wi = 0
        gi = 0
        previous_assistant_ids: list[str] = []
        previous_role: str | None = None
        while wi < len(expected_messages):
            want = expected_messages[wi]
            if not isinstance(want, dict):
                raise AssertionError(f"{label}: message {wi} expected message is invalid")
            single_matched = False
            if gi < len(actual):
                try:
                    _assert_message_equal_strict(want, actual[gi], f"{label}: message {wi}")
                    single_matched = True
                except AssertionError:
                    single_matched = False
            if single_matched:
                if want.get("role") == "assistant":
                    previous_assistant_ids = _assistant_tool_use_ids(want, f"{label}: message {wi}")
                else:
                    previous_assistant_ids = []
                previous_role = want.get("role")
                wi += 1
                gi += 1
                continue
            eligible = False
            if want.get("role") == "user" and isinstance(want.get("content"), list):
                try:
                    eligible = _split_expected_user_message(want, f"{label}: message {wi}") is not None
                except AssertionError:
                    eligible = False
            if eligible:
                if previous_role != "assistant" or not previous_assistant_ids:
                    raise AssertionError(
                        f"{label}: message {wi} tool_result has no preceding assistant tool_use turn"
                    )
                next_gi, split_info = _match_split_user_message(
                    want, actual, gi, wi, label, previous_assistant_ids,
                )
                split_messages.append(split_info)
                previous_assistant_ids = []
                previous_role = "user"
                wi += 1
                gi = next_gi
                continue
            if gi >= len(actual):
                raise AssertionError(f"{label}: Messages history length changed in transit")
            _assert_message_equal_strict(want, actual[gi], f"{label}: message {wi}")
            raise AssertionError(f"{label}: message {wi} changed in transit")
        if gi != len(actual):
            raise AssertionError(f"{label}: Messages history length changed in transit")
        result.update(
            status="equivalent_after_tool_result_split",
            equivalent_after_tool_result_split=True,
            split_messages=split_messages,
            first_mismatch=None,
        )
        result["expected_summary"] = summarize_messages(expected_messages)
        result["actual_summary"] = summarize_messages(actual)
        return result
    except AssertionError as exc:
        result["status"] = "semantic_mismatch"
        result["equivalent_after_tool_result_split"] = False
        result["first_mismatch"] = {"message": str(exc)}
        result["expected_summary"] = summarize_messages(expected_messages) if isinstance(expected_messages, list) else None
        result["actual_summary"] = summarize_messages(actual) if isinstance(actual, list) else None
        return result


def assert_messages_transit(record: dict[str, Any], expected_messages: list[dict[str, Any]], label: str) -> None:
    result = evaluate_messages_transit(record, expected_messages, label)
    if result["status"] == "semantic_mismatch":
        mismatch = result.get("first_mismatch") or {}
        raise AssertionError(mismatch.get("message") or f"{label}: Messages history changed in transit")


def assert_messages_tools_transit(record: dict[str, Any], body: dict[str, Any], label: str) -> None:
    expected = body.get("tools")
    actual = record.get("tools")
    if expected is None:
        if actual not in (None, []):
            raise AssertionError(f"{label}: unexpected tools reached the mock")
        return
    if not isinstance(actual, list) or len(actual) != len(expected):
        raise AssertionError(f"{label}: tools changed in transit")
    allowed = {"name", "description", "input_schema"}
    for index, (want, got) in enumerate(zip(expected, actual)):
        where = f"{label}: tool {index}"
        if not isinstance(want, dict) or not isinstance(got, dict):
            raise AssertionError(f"{where} must be a mapping")
        if set(got) - allowed:
            raise AssertionError(f"{where} has unexpected fields")
        if not {"name", "input_schema"}.issubset(got):
            raise AssertionError(f"{where} is missing required fields")
        if not isinstance(got.get("name"), str) or got.get("name") != want.get("name") or not got["name"]:
            raise AssertionError(f"{where} name changed in transit")
        want_description = want.get("description", "")
        got_description = got.get("description", "")
        if not isinstance(want_description, str) or not isinstance(got_description, str):
            raise AssertionError(f"{where} description must be a string")
        if got_description != want_description:
            raise AssertionError(f"{where} description changed in transit")
        want_schema = want.get("input_schema")
        got_schema = got.get("input_schema")
        if not isinstance(want_schema, dict):
            raise AssertionError(f"{where} expected input_schema is invalid")
        if not isinstance(got_schema, dict) or got_schema != want_schema:
            raise AssertionError(f"{where} input_schema changed in transit")


def _summarize_tool_use_block(block: dict[str, Any]) -> dict[str, Any]:
    input_value = block.get("input")
    input_summary: dict[str, Any] = {"type": type(input_value).__name__}
    if isinstance(input_value, dict):
        input_summary["keys"] = sorted(str(key) for key in input_value.keys())
        input_summary["field_types"] = {
            str(key): type(value).__name__ for key, value in input_value.items()
        }
    return {
        "id": block.get("id") if isinstance(block.get("id"), str) else None,
        "name": block.get("name") if isinstance(block.get("name"), str) else None,
        "input": input_summary,
    }


def _summarize_content_block(block: Any) -> dict[str, Any]:
    if not isinstance(block, dict):
        return {"type": type(block).__name__}
    block_type = block.get("type")
    summary: dict[str, Any] = {
        "type": block_type if isinstance(block_type, str) else type(block_type).__name__,
    }
    if block_type == "text":
        text = block.get("text")
        summary["text_type"] = type(text).__name__
        summary["text_length"] = len(text) if isinstance(text, str) else None
    elif block_type == "tool_use":
        summary.update(_summarize_tool_use_block(block))
    else:
        summary["fields"] = sorted(str(key) for key in block.keys())[:16]
    return summary


def summarize_messages_response(raw: str) -> Any:
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {"parse_error": True, "raw_length": len(raw)}
    if not isinstance(payload, dict):
        return {"type": type(payload).__name__}
    content = payload.get("content")
    model = payload.get("model")
    stop_reason = payload.get("stop_reason")
    usage = payload.get("usage")
    return {
        "type": payload.get("type") if isinstance(payload.get("type"), str) else type(payload.get("type")).__name__,
        "role": payload.get("role") if isinstance(payload.get("role"), str) else type(payload.get("role")).__name__,
        "model": model if isinstance(model, str) else type(model).__name__,
        "stop_reason": stop_reason if isinstance(stop_reason, str) else type(stop_reason).__name__,
        "usage": usage if isinstance(usage, dict) else type(usage).__name__,
        "content_block_count": len(content) if isinstance(content, list) else None,
        "content_blocks": [
            _summarize_content_block(block) for block in content[:16]
        ] if isinstance(content, list) else None,
    }


def _summarize_tools(tools: Any) -> Any:
    if tools is None:
        return {"present": False, "count": 0, "tools": []}
    if not isinstance(tools, list):
        return {"present": True, "type": type(tools).__name__}
    summary = []
    for tool in tools[:16]:
        if not isinstance(tool, dict):
            summary.append({"type": type(tool).__name__})
            continue
        function = tool.get("function") if isinstance(tool.get("function"), dict) else None
        schema = tool.get("input_schema")
        if schema is None and isinstance(tool.get("parameters"), dict):
            schema = tool["parameters"]
        if schema is None and function is not None:
            schema = function.get("parameters")
        properties = schema.get("properties") if isinstance(schema, dict) else None
        required = schema.get("required") if isinstance(schema, dict) else None
        name = tool.get("name")
        if not isinstance(name, str) and function is not None:
            name = function.get("name")
        summary.append({
            "name": name if isinstance(name, str) else None,
            "schema_type": schema.get("type") if isinstance(schema, dict) else None,
            "property_names": sorted(str(key) for key in properties) if isinstance(properties, dict) else None,
            "property_types": {
                str(key): (value.get("type") if isinstance(value, dict) else type(value).__name__)
                for key, value in properties.items()
            } if isinstance(properties, dict) else None,
            "required": [str(item) for item in required] if isinstance(required, list) else None,
        })
    return {"present": True, "count": len(tools), "tools": summary}


def _tool_choice_summary(present: bool, value: Any) -> dict[str, Any]:
    if not present:
        return {"present": False, "type": None, "semantic": None}
    if isinstance(value, dict):
        kind = value.get("type")
        semantic = kind if isinstance(kind, str) else None
        if semantic == "tool" and isinstance(value.get("name"), str):
            semantic = "tool:" + value["name"]
        return {"present": True, "type": "dict", "semantic": semantic}
    if isinstance(value, str):
        return {"present": True, "type": "str", "semantic": value}
    return {"present": True, "type": type(value).__name__, "semantic": None}


_TOOL_CHOICE_STRING_SEMANTICS = {
    "auto": "auto",
    "none": "none",
    "any": "required",
    "required": "required",
}


def _declared_tool_names(body: dict[str, Any]) -> list[str]:
    tools = body.get("tools")
    if not isinstance(tools, list):
        return []
    names: list[str] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        name = tool.get("name")
        if not isinstance(name, str):
            function = tool.get("function")
            name = function.get("name") if isinstance(function, dict) else None
        if isinstance(name, str) and name:
            names.append(name)
    return names


def normalize_tool_choice(body: dict[str, Any], where: str) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise AssertionError(f"{where}: request body must be an object")
    if "tool_choice" not in body:
        return {"present": False, "form": None, "semantic": "absent", "raw_type": None}
    value = body.get("tool_choice")
    if value is None:
        raise AssertionError(f"{where}: tool_choice must not be null")
    if isinstance(value, str):
        semantic = _TOOL_CHOICE_STRING_SEMANTICS.get(value)
        if semantic is None:
            raise AssertionError(f"{where}: invalid tool_choice string {value!r}")
        return {"present": True, "form": "string", "semantic": semantic, "raw_type": value}
    if isinstance(value, dict):
        kind = value.get("type")
        if not isinstance(kind, str) or not kind:
            raise AssertionError(f"{where}: tool_choice type must be a non-empty string")
        if kind in {"auto", "none", "any", "required"}:
            if set(value) != {"type"}:
                raise AssertionError(f"{where}: tool_choice has unexpected fields")
            semantic = "required" if kind in {"any", "required"} else kind
            return {"present": True, "form": "dict", "semantic": semantic, "raw_type": kind}
        if kind == "tool":
            if set(value) != {"type", "name"}:
                raise AssertionError(f"{where}: named tool_choice must contain exactly type and name")
            name = value.get("name")
            if not isinstance(name, str) or not name:
                raise AssertionError(f"{where}: named tool_choice name must be a non-empty string")
            return {
                "present": True, "form": "dict", "semantic": f"tool:{name}",
                "raw_type": kind, "tool_name": name,
            }
        raise AssertionError(f"{where}: invalid tool_choice type {kind!r}")
    raise AssertionError(f"{where}: tool_choice must be a string or object")


def validate_tool_choice_transit(
    client_body: dict[str, Any], upstream_body: dict[str, Any], label: str,
) -> dict[str, Any]:
    client = normalize_tool_choice(client_body, f"{label}: client")
    upstream = normalize_tool_choice(upstream_body, f"{label}: upstream")
    client_tool_names = _declared_tool_names(client_body)
    has_tools = isinstance(client_body.get("tools"), list) and bool(client_body.get("tools"))
    if client["present"] and client["semantic"].startswith("tool:"):
        if client["tool_name"] not in client_tool_names:
            raise AssertionError(
                f"{label}: client named tool_choice references undeclared tool {client['tool_name']!r}"
            )
    if client["present"]:
        if not upstream["present"]:
            raise AssertionError(
                f"{label}: explicit tool_choice {client['semantic']} was dropped in transit"
            )
        if upstream["semantic"] != client["semantic"]:
            raise AssertionError(
                f"{label}: tool_choice changed in transit: {client['semantic']} -> {upstream['semantic']}"
            )
    elif has_tools:
        if upstream["semantic"] not in {"absent", "auto"}:
            raise AssertionError(
                f"{label}: router changed default tool_choice to {upstream['semantic']}"
            )
    elif upstream["semantic"] != "absent":
        raise AssertionError(
            f"{label}: unexpected tool_choice {upstream['semantic']} without declared tools"
        )
    if upstream["semantic"].startswith("tool:"):
        if upstream["tool_name"] not in client_tool_names:
            raise AssertionError(
                f"{label}: upstream named tool_choice references undeclared tool {upstream['tool_name']!r}"
            )
    return {
        "client": client,
        "upstream": upstream,
        "declared_tool_count": len(client_tool_names),
        "router_materialized": (not client["present"]) and upstream["present"],
    }


def _summarize_client_request(body: dict[str, Any]) -> dict[str, Any]:
    messages = body.get("messages")
    return {
        "requested_model": body.get("model") if isinstance(body.get("model"), str) else None,
        "message_count": len(messages) if isinstance(messages, list) else None,
        "message_roles": [
            message.get("role") if isinstance(message, dict) else None for message in messages[:32]
        ] if isinstance(messages, list) else None,
        "has_tools": "tools" in body and body.get("tools") is not None,
        "tools": _summarize_tools(body.get("tools")),
        "tool_choice": _tool_choice_summary(
            "tool_choice" in body and body.get("tool_choice") is not None, body.get("tool_choice"),
        ),
        "messages": summarize_messages(messages),
    }


def _summarize_upstream_record(record: dict[str, Any]) -> dict[str, Any]:
    body = record.get("body") if isinstance(record.get("body"), dict) else {}
    if "tool_choice" in body:
        choice_present = body.get("tool_choice") is not None
        choice_value = body.get("tool_choice")
    else:
        choice_present = record.get("tool_choice") is not None
        choice_value = record.get("tool_choice")
    tools_value = record.get("tools") if record.get("tools") is not None else body.get("tools")
    messages_value = record.get("messages") if record.get("messages") is not None else body.get("messages")
    return {
        "path": record.get("path") if isinstance(record.get("path"), str) else None,
        "model": record.get("model") if isinstance(record.get("model"), str) else None,
        "body_type": type(record.get("body")).__name__,
        "body_model": body.get("model") if isinstance(body.get("model"), str) else None,
        "tools": _summarize_tools(tools_value),
        "tool_choice": _tool_choice_summary(choice_present, choice_value),
        "messages": summarize_messages(messages_value),
        "x_api_key_present": bool(record.get("x_api_key_present")),
        "x_api_key_fingerprint_match": record.get("x_api_key_sha256") == EXPECTED_API_KEY_SHA256,
        "authorization_present": bool(record.get("authorization_present")),
        "authorization_fingerprint_match": record.get("authorization_sha256") == EXPECTED_AUTH_SHA256,
    }


def _first_declared_tool(upstream_body: dict[str, Any]) -> dict[str, Any] | None:
    tools = upstream_body.get("tools")
    if isinstance(tools, list) and tools and isinstance(tools[0], dict):
        return tools[0]
    return None


def _first_tool_name(upstream_body: dict[str, Any]) -> str:
    tool = _first_declared_tool(upstream_body)
    if tool is not None:
        name = tool.get("name")
        if isinstance(name, str) and name:
            return name
        function = tool.get("function")
        if isinstance(function, dict) and isinstance(function.get("name"), str) and function["name"]:
            return function["name"]
    return "mock_tool"


def _independent_messages_contract(upstream_body: dict[str, Any]) -> dict[str, Any]:
    """Derive the expected Messages terminal independently from the upstream request."""
    messages = upstream_body.get("messages")
    texts: list[str] = []
    has_tool_result = False
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict):
                continue
            if message.get("role") == "tool":
                has_tool_result = True
            content = message.get("content")
            if isinstance(content, str):
                texts.append(content)
            elif isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "tool_result":
                        has_tool_result = True
                    if block.get("type") == "text" and isinstance(block.get("text"), str):
                        texts.append(block["text"])
    joined = "\n".join(texts)
    tools = upstream_body.get("tools")
    has_tools = isinstance(tools, list) and bool(tools)
    choice_present = "tool_choice" in upstream_body and upstream_body.get("tool_choice") is not None
    choice = upstream_body.get("tool_choice")
    choice_disabled = choice == "none" or (isinstance(choice, dict) and choice.get("type") == "none")
    wants_tool = False
    read_call = False
    if not has_tool_result and has_tools and not choice_disabled:
        if "[MOCK_READ_OK]" in joined:
            wants_tool = True
            read_call = True
        elif "[MOCK_TEXT]" in joined:
            wants_tool = False
        elif choice_present:
            wants_tool = True
        else:
            wants_tool = "[MOCK_TOOL]" in joined
    if wants_tool:
        tool_name = "read" if read_call else _first_tool_name(upstream_body)
        return {
            "kind": "tool_use",
            "tool_name": tool_name,
            "tool_input": dict(EXPECTED_MESSAGES_TOOL_INPUTS.get(tool_name, {})),
            "has_tool_result": has_tool_result,
            "tool_choice_disabled": choice_disabled,
        }
    return {
        "kind": "text",
        "text": "mock tool result received" if has_tool_result else "def merge_sorted_lists(a, b):\n    return sorted(a + b)",
        "has_tool_result": has_tool_result,
        "tool_choice_disabled": choice_disabled,
    }


def _independent_openai_contract(upstream_body: dict[str, Any]) -> dict[str, Any]:
    """Derive the expected OpenAI terminal independently from the upstream request."""
    messages = upstream_body.get("messages")
    has_tool_result = False
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict):
                continue
            if message.get("role") == "tool":
                has_tool_result = True
            content = message.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        has_tool_result = True
    tools = upstream_body.get("tools")
    has_tools = isinstance(tools, list) and bool(tools)
    choice = upstream_body.get("tool_choice")
    choice_disabled = choice == "none" or (isinstance(choice, dict) and choice.get("type") == "none")
    wants_tool = (not has_tool_result) and has_tools and (not choice_disabled)
    if wants_tool:
        tool_name = _first_tool_name(upstream_body)
        return {
            "kind": "tool_calls",
            "tool_name": tool_name,
            "tool_input": dict(EXPECTED_MESSAGES_TOOL_INPUTS.get(tool_name, {})),
            "has_tool_result": has_tool_result,
            "tool_choice_disabled": choice_disabled,
        }
    return {
        "kind": "text",
        "text": "mock tool result received" if has_tool_result else "def merge_sorted_lists(a, b):\n    return sorted(a + b)",
        "has_tool_result": has_tool_result,
        "tool_choice_disabled": choice_disabled,
    }


_JSON_TYPE_CHECKS = {
    "string": lambda value: isinstance(value, str),
    "integer": lambda value: isinstance(value, int) and not isinstance(value, bool),
    "number": lambda value: isinstance(value, (int, float)) and not isinstance(value, bool),
    "boolean": lambda value: isinstance(value, bool),
    "array": lambda value: isinstance(value, list),
    "object": lambda value: isinstance(value, dict),
    "null": lambda value: value is None,
}


def _validate_tool_input_against_schema(
    input_obj: dict[str, Any], upstream_body: dict[str, Any], label: str, tool_name: str | None = None,
) -> None:
    declared = _declared_tool_schemas(upstream_body)
    if not declared:
        raise AssertionError(f"{label}: upstream request declares no tool for tool_use validation")
    if tool_name is None:
        tool = _first_declared_tool(upstream_body)
        if tool is None:
            raise AssertionError(f"{label}: upstream request declares no tool for tool_use validation")
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            function = tool.get("function")
            name = function.get("name") if isinstance(function, dict) else None
        if not isinstance(name, str) or not name:
            raise AssertionError(f"{label}: declared tool name is missing")
    else:
        name = tool_name
    if name not in declared:
        raise AssertionError(f"{label}: tool_use references undeclared tool {name!r}")
    _validate_tool_input_schema(input_obj, declared[name], label, name)


def _check_response_envelope(payload: dict[str, Any], label: str) -> None:
    if payload.get("type") != "message" or payload.get("role") != "assistant":
        raise AssertionError(f"{label}: invalid Messages response envelope")


def _check_response_model(payload: dict[str, Any], model: str, label: str) -> None:
    if payload.get("model") != model:
        raise AssertionError(f"{label}: Messages response model mismatch")


def _check_response_usage(payload: dict[str, Any], label: str) -> None:
    if payload.get("usage") != {"input_tokens": 20, "output_tokens": 8}:
        raise AssertionError(f"{label}: Messages usage mismatch")


def _check_response_content_shape(payload: dict[str, Any], label: str) -> None:
    content = payload.get("content")
    if not isinstance(content, list) or not content:
        raise AssertionError(f"{label}: Messages response has no content blocks")
    for index, block in enumerate(content):
        if not isinstance(block, dict):
            raise AssertionError(f"{label}: Messages response block {index} is not an object")
        block_type = block.get("type")
        if block_type not in {"text", "tool_use"}:
            raise AssertionError(f"{label}: Messages response block {index} has unexpected type {block_type!r}")


def _check_response_terminal(
    payload: dict[str, Any], contract: dict[str, Any], label: str,
) -> None:
    content = payload.get("content")
    if contract["kind"] == "tool_use":
        if payload.get("stop_reason") != "tool_use":
            raise AssertionError(
                f"{label}: Messages response terminal mismatch "
                f"(expected tool_use, got {payload.get('stop_reason')!r})"
            )
        if (
            not isinstance(content, list)
            or len(content) != 1
            or not isinstance(content[0], dict)
            or content[0].get("type") != "tool_use"
        ):
            raise AssertionError(f"{label}: Messages response must contain exactly one tool_use block")
        return
    if payload.get("stop_reason") != "end_turn":
        raise AssertionError(
            f"{label}: Messages response terminal mismatch "
            f"(expected end_turn, got {payload.get('stop_reason')!r})"
        )
    if not isinstance(content, list) or not content:
        raise AssertionError(f"{label}: Messages response has no content blocks")
    texts: list[str] = []
    for index, block in enumerate(content):
        if not isinstance(block, dict) or block.get("type") != "text":
            raise AssertionError(f"{label}: Messages response block {index} must be text")
        text = block.get("text")
        if not isinstance(text, str):
            raise AssertionError(f"{label}: Messages response block {index} text must be a string")
        if not text.strip():
            raise AssertionError(f"{label}: Messages response block {index} text is empty")
        texts.append(text)
    if "".join(texts) != contract["text"]:
        raise AssertionError(f"{label}: Messages response text mismatch")


def _check_tool_use_contract(
    payload: dict[str, Any], upstream_body: dict[str, Any], contract: dict[str, Any], label: str,
) -> None:
    content = payload.get("content")
    if (
        not isinstance(content, list)
        or len(content) != 1
        or not isinstance(content[0], dict)
        or content[0].get("type") != "tool_use"
    ):
        raise AssertionError(f"{label}: Messages response must contain exactly one tool_use block")
    block = content[0]
    if set(block) != {"type", "id", "name", "input"}:
        raise AssertionError(f"{label}: Messages response tool_use fields mismatch")
    if block.get("id") != "call_mock_1":
        raise AssertionError(f"{label}: Messages response tool_use id mismatch")
    if not isinstance(block.get("name"), str) or block.get("name") != contract["tool_name"]:
        raise AssertionError(f"{label}: Messages response tool_use name mismatch")
    input_obj = block.get("input")
    if not isinstance(input_obj, dict):
        raise AssertionError(f"{label}: Messages response tool_use input must be an object")
    _validate_tool_input_against_schema(input_obj, upstream_body, label, block.get("name"))
    if input_obj != contract["tool_input"]:
        raise AssertionError(f"{label}: Messages response tool_use input does not match mock contract")


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_canonical(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return _sha256_text(encoded)


def _summarize_text_block(block: dict[str, Any]) -> dict[str, Any]:
    text = block.get("text")
    if isinstance(text, str):
        return {"type": "text", "text_length": len(text), "text_sha256": _sha256_text(text)}
    return {"type": "text", "text_type": type(text).__name__, "text_length": None, "text_sha256": None}


def _summarize_tool_result_block(block: dict[str, Any]) -> dict[str, Any]:
    content = block.get("content")
    normalized_texts: list[str] | None = None
    if isinstance(content, str):
        normalized_texts = [content]
        content_summary: dict[str, Any] = {
            "type": "string",
            "length": len(content),
            "sha256": _sha256_text(content),
        }
    elif isinstance(content, list):
        if all(
            isinstance(item, dict)
            and set(item) == {"type", "text"}
            and item.get("type") == "text"
            and isinstance(item.get("text"), str)
            for item in content
        ):
            normalized_texts = [item["text"] for item in content]
            content_summary = {
                "type": "blocks",
                "block_count": len(content),
                "text_lengths": [len(text) for text in normalized_texts],
                "text_sha256": [_sha256_text(text) for text in normalized_texts],
            }
        else:
            content_summary = {"type": "blocks", "block_count": len(content), "shape_valid": False}
    else:
        content_summary = {"type": type(content).__name__}
    if normalized_texts is not None:
        content_summary["normalized_texts_sha256"] = _sha256_canonical(normalized_texts)
    summary: dict[str, Any] = {
        "type": "tool_result",
        "tool_use_id": block.get("tool_use_id") if isinstance(block.get("tool_use_id"), str) else None,
        "content": content_summary,
        "is_error": {
            "present": "is_error" in block,
            "type": type(block.get("is_error")).__name__ if "is_error" in block else None,
            "value": block.get("is_error") if isinstance(block.get("is_error"), bool) else None,
        },
    }
    return summary


def _summarize_message_block(block: Any) -> dict[str, Any]:
    if not isinstance(block, dict):
        return {"type": type(block).__name__}
    block_type = block.get("type")
    if block_type == "text":
        return _summarize_text_block(block)
    if block_type == "tool_use":
        summary = _summarize_tool_use_block(block)
        input_value = block.get("input")
        summary["input"]["sha256"] = _sha256_canonical(input_value) if isinstance(input_value, dict) else None
        return {"type": "tool_use", **summary}
    if block_type == "tool_result":
        return _summarize_tool_result_block(block)
    return {
        "type": block_type if isinstance(block_type, str) else type(block_type).__name__,
        "fields": sorted(str(key) for key in block.keys())[:16],
    }


def summarize_messages(messages: Any, limit: int = 64) -> Any:
    if not isinstance(messages, list):
        return None
    roles = [
        message.get("role") if isinstance(message, dict) else type(message).__name__
        for message in messages
    ]
    summary = []
    for message in messages[:limit]:
        if not isinstance(message, dict):
            summary.append({"role": None, "content_type": type(message).__name__})
            continue
        content = message.get("content")
        if isinstance(content, str):
            content_summary: dict[str, Any] = {
                "type": "string",
                "length": len(content),
                "sha256": _sha256_text(content),
            }
        elif isinstance(content, list):
            content_summary = {
                "type": "blocks",
                "block_count": len(content),
                "truncated": len(content) > limit,
                "blocks": [_summarize_message_block(block) for block in content[:limit]],
            }
        else:
            content_summary = {"type": type(content).__name__}
        summary.append({"role": message.get("role"), "content": content_summary})
    return {
        "count": len(messages),
        "roles": roles,
        "truncated": len(messages) > limit,
        "messages": summary,
    }


def run_dev_case(
    port: int, case: dict[str, Any], policy: str, mock_log: Path, trace: dict[str, Any] | None = None,
) -> dict[str, Any]:
    label = case["case_id"]
    expected = policy_expectation(case, policy)
    provider_model = PROVIDER_MODELS[expected["logical_model"]]
    if trace is not None:
        trace.update({
            "expected_logical_model": expected["logical_model"],
            "expected_decisions": list(expected["acceptable_decisions"]),
            "expected_provider_model": provider_model,
            "requested_model": case["requested_model"],
        })
    body = dev_request_body(case)
    before = len(read_records(mock_log))
    if trace is not None:
        trace["mock_requests_before"] = before
        trace["request_message_count"] = len(body["messages"])
        trace["request_message_roles"] = [message.get("role") for message in body["messages"]]
        trace["request_has_tools"] = "tools" in body
    status, headers, raw = post_chat(port, body)
    if trace is not None:
        trace["status"] = status
        trace["response_headers"] = {
            "content_type": headers.get("content-type"),
            "selected_model": headers.get("x-vsr-selected-model"),
            "selected_decision": headers.get("x-vsr-selected-decision"),
            "response_path": headers.get("x-vsr-response-path"),
        }
    assert_content_type(headers, False, label)
    records = read_records(mock_log)
    if trace is not None:
        trace["mock_requests_after"] = len(records)
    if len(records) != before + 1:
        raise AssertionError(f"{label}: expected one mock request, got {len(records) - before}")
    mock = records[-1]
    if trace is not None:
        trace["mock_path"] = mock.get("path")
        trace["mock_model"] = mock.get("model")
        trace["mock_authorization_present"] = mock.get("authorization_present")
        trace["actual_messages_summary"] = summarize_messages(mock.get("messages"))
    summary = summarize_response(raw, stream=False)
    if status != 200 or summary["error"]:
        raise AssertionError(f"{label}: HTTP {status} or explicit error response")
    if headers.get("x-vsr-selected-model") != expected["logical_model"]:
        raise AssertionError(
            f"{label}: selected model {headers.get('x-vsr-selected-model')} != {expected['logical_model']}"
        )
    decision = headers.get("x-vsr-selected-decision")
    if decision not in expected["acceptable_decisions"]:
        raise AssertionError(
            f"{label}: decision {decision} not in {expected['acceptable_decisions']}"
        )
    if headers.get("x-vsr-response-path") != "upstream":
        raise AssertionError(f"{label}: response path {headers.get('x-vsr-response-path')} != upstream")
    if mock["path"] != "/step_plan/v1/chat/completions":
        raise AssertionError(f"{label}: unexpected mock path {mock['path']}")
    if mock["model"] != provider_model or mock["body"].get("model") != provider_model:
        raise AssertionError(f"{label}: mock backend model mismatch")
    if not mock.get("authorization_present") or mock["authorization_sha256"] != EXPECTED_AUTH_SHA256:
        raise AssertionError(f"{label}: Authorization fingerprint mismatch")
    if normalized_dev_messages(mock["messages"]) != normalized_dev_messages(case_messages(case)):
        raise AssertionError(f"{label}: messages changed in transit")
    if mock.get("tools") != case.get("optional_tools"):
        raise AssertionError(f"{label}: tools changed in transit")
    if summary["model"] != provider_model:
        raise AssertionError(f"{label}: response model {summary['model']} != {provider_model}")
    if summary["finish_reason"] not in {"stop", "tool_calls"}:
        raise AssertionError(f"{label}: invalid finish_reason {summary['finish_reason']}")
    upstream_body = mock.get("body") if isinstance(mock.get("body"), dict) else {}
    contract = _independent_openai_contract(upstream_body)
    message = summary["message"]
    tool_calls = message.get("tool_calls")
    if tool_calls is not None:
        assert_valid_tool_calls(tool_calls, label, upstream_body)
    if contract["kind"] == "tool_calls":
        if summary["finish_reason"] != "tool_calls":
            raise AssertionError(
                f"{label}: expected tool_calls terminal from upstream contract, got {summary['finish_reason']!r}"
            )
        if not isinstance(tool_calls, list) or not tool_calls:
            raise AssertionError(f"{label}: tool_calls finish without tool_calls")
        if len(tool_calls) != 1:
            raise AssertionError(f"{label}: expected exactly one tool call, got {len(tool_calls)}")
        call = tool_calls[0]
        if call.get("id") != "call_mock_1":
            raise AssertionError(f"{label}: tool call id mismatch")
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        if function.get("name") != contract["tool_name"]:
            raise AssertionError(f"{label}: tool call name does not match mock contract")
        parsed = _parse_tool_arguments(function.get("arguments"), f"{label}: tool call")
        if parsed != contract["tool_input"]:
            raise AssertionError(f"{label}: tool call arguments do not match mock contract")
    else:
        if summary["finish_reason"] != "stop":
            raise AssertionError(
                f"{label}: expected text terminal from upstream contract, got {summary['finish_reason']!r}"
            )
        if tool_calls not in (None, []):
            raise AssertionError(f"{label}: unexpected tool_calls for text terminal")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise AssertionError(f"{label}: stop response requires non-empty content")
    assert_complete_usage(summary["usage"], label)
    return {
        "case_id": label,
        "group": case.get("group"),
        "category": case.get("category"),
        "held_out": bool(case.get("held_out", False)),
        "profile": "openai",
        "policy": policy,
        "requested_model": case["requested_model"],
        "expected_logical_model": expected["logical_model"],
        "expected_decisions": list(expected["acceptable_decisions"]),
        "selected_model": headers.get("x-vsr-selected-model"),
        "decision": decision,
        "response_path": headers.get("x-vsr-response-path"),
        "provider_model": mock["model"],
        "mock_path": mock["path"],
        "mock_requests_delta": len(records) - before,
        "auth_ok": True,
        "transit_ok": True,
        "tools_transit_ok": True,
        "finish_reason": summary["finish_reason"],
        "terminal_reason": summary["finish_reason"],
        "response_kind": "tool_calls" if summary["finish_reason"] == "tool_calls" else "text",
        "status": "PASS",
    }


def _check_entry(status: str, detail: str | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {"status": status}
    if detail:
        entry["detail"] = detail
    return entry


def _read_records_safe(path: Path) -> tuple[list[dict[str, Any]] | None, str | None]:
    try:
        records = read_records(path)
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if not isinstance(records, list) or any(not isinstance(record, dict) for record in records):
        return None, "mock request log contains non-mapping records"
    return records, None


def _check_http_status(status: int, label: str) -> None:
    if status != 200:
        raise AssertionError(f"{label}: HTTP {status}")


def _check_selected_model(headers: dict[str, str], expected: dict[str, Any], label: str) -> None:
    if headers.get("x-vsr-selected-model") != expected["logical_model"]:
        raise AssertionError(
            f"{label}: selected model {headers.get('x-vsr-selected-model')} != {expected['logical_model']}"
        )


def _check_decision(headers: dict[str, str], expected: dict[str, Any], label: str) -> None:
    decision = headers.get("x-vsr-selected-decision")
    if decision not in expected["acceptable_decisions"]:
        raise AssertionError(f"{label}: decision {decision} not in {expected['acceptable_decisions']}")


def _check_response_path(headers: dict[str, str], label: str) -> None:
    response_path = headers.get("x-vsr-response-path")
    if response_path is not None and response_path != "upstream":
        raise AssertionError(f"{label}: response path {response_path} != upstream")


def _check_record_path(record: dict[str, Any], label: str) -> None:
    if record.get("path") != "/step_plan/v1/messages":
        raise AssertionError(f"{label}: unexpected Messages backend path {record.get('path')!r}")


def _check_x_api_key_present(record: dict[str, Any], label: str) -> None:
    if not record.get("x_api_key_present"):
        raise AssertionError(f"{label}: x-api-key missing")


def _check_x_api_key_fingerprint(record: dict[str, Any], label: str) -> None:
    if record.get("x_api_key_sha256") != EXPECTED_API_KEY_SHA256:
        raise AssertionError(f"{label}: x-api-key fingerprint mismatch")


def _check_record_model(record: dict[str, Any], provider_model: str, label: str) -> None:
    if record.get("model") != provider_model:
        raise AssertionError(f"{label}: mock provider model mismatch")


def _check_body_model(record: dict[str, Any], provider_model: str, label: str) -> None:
    body = record.get("body")
    if not isinstance(body, dict) or body.get("model") != provider_model:
        raise AssertionError(f"{label}: mock body model mismatch")


def _redact_contract(contract: dict[str, Any]) -> dict[str, Any]:
    redacted = {
        key: value for key, value in contract.items()
        if key not in {"tool_input", "text"}
    }
    tool_input = contract.get("tool_input")
    if isinstance(tool_input, dict):
        redacted["tool_input_keys"] = sorted(str(key) for key in tool_input.keys())
        redacted["tool_input_field_types"] = {
            str(key): type(value).__name__ for key, value in tool_input.items()
        }
    text = contract.get("text")
    if isinstance(text, str):
        redacted["text_length"] = len(text)
    return redacted


def run_dev_case_messages(
    port: int, case: dict[str, Any], policy: str, mock_log: Path,
    trace: dict[str, Any] | None = None, case_index: int | None = None,
) -> dict[str, Any]:
    label = case["case_id"]
    expected = policy_expectation(case, policy)
    provider_model = PROVIDER_MODELS[expected["logical_model"]]
    evidence: dict[str, Any] = {
        "case_id": label,
        "group": case.get("group"),
        "category": case.get("category"),
        "profile": "messages",
        "policy": policy,
        "case_index": case_index,
        "expected": {
            "logical_model": expected["logical_model"],
            "acceptable_decisions": list(expected["acceptable_decisions"]),
            "provider_model": provider_model,
        },
        "checks": {},
        "errors": [],
    }
    if trace is not None:
        trace["evidence"] = evidence
        trace.update({
            "expected_logical_model": expected["logical_model"],
            "expected_decisions": list(expected["acceptable_decisions"]),
            "expected_provider_model": provider_model,
            "requested_model": case.get("requested_model"),
        })
    first_error: AssertionError | None = None

    def record_check(name: str, fn) -> bool:
        nonlocal first_error
        try:
            fn()
        except AssertionError as exc:
            detail = str(exc)
            evidence["checks"][name] = _check_entry("failed", detail)
            if first_error is None:
                first_error = exc
            return False
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            evidence["checks"][name] = _check_entry("failed", detail)
            if first_error is None:
                first_error = AssertionError(f"{label}: {name} check failed: {detail}")
            return False
        evidence["checks"][name] = _check_entry("passed")
        return True

    def mark_not_run(names: list[str], status: str = "not_run", detail: str | None = None) -> None:
        for name in names:
            if name not in evidence["checks"]:
                evidence["checks"][name] = _check_entry(status, detail)

    try:
        body = dev_messages_body(case)
    except Exception as exc:
        detail = str(exc)
        evidence["checks"]["request_build"] = _check_entry("failed", detail)
        evidence["errors"].append(detail)
        raise AssertionError(detail) from exc
    evidence["checks"]["request_build"] = _check_entry("passed")
    client_request = _summarize_client_request(body)
    evidence["client_request"] = client_request
    client_tool_choice_present = client_request["tool_choice"]["present"]

    records_before, log_error_before = _read_records_safe(mock_log)
    before_records = len(records_before) if records_before is not None else None
    evidence["mock_requests_before"] = before_records
    if log_error_before:
        evidence["mock_log_error_before"] = log_error_before

    status: int | None = None
    headers: dict[str, str] = {}
    raw = ""
    try:
        status, headers, raw = post_messages(port, body)
    except HTTPError as exc:
        status = exc.code
        headers = {
            str(key).lower(): value for key, value in (exc.headers.items() if exc.headers else [])
        }
        try:
            raw = exc.read().decode("utf-8", "replace")
        except Exception:
            raw = ""
        finally:
            try:
                exc.close()
            except Exception:
                pass
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}"
        evidence["client_error"] = detail
        evidence["checks"]["http_status"] = _check_entry("failed", detail)
        first_error = AssertionError(f"{label}: HTTP request failed: {detail}")
        records_after, log_error_after = _read_records_safe(mock_log)
        after_records = len(records_after) if records_after is not None else None
        evidence["mock_requests_after"] = after_records
        delta_after = (
            after_records - before_records
            if after_records is not None and before_records is not None else None
        )
        evidence["mock_requests_delta"] = delta_after
        if log_error_after:
            evidence["mock_log_error_after"] = log_error_after
        if log_error_after or records_after is None or before_records is None:
            evidence["checks"]["mock_request_count"] = _check_entry(
                "insufficient_evidence", "mock request log unavailable after HTTP failure",
            )
            evidence["upstream"] = {
                "available": False,
                "reason": "http_request_failed_mock_log_unavailable",
            }
        elif delta_after == 0:
            evidence["checks"]["mock_request_count"] = _check_entry(
                "failed", "expected one mock request, got 0",
            )
            evidence["upstream"] = {"available": False, "reason": "http_request_failed_no_new_request"}
        elif delta_after == 1 and 0 <= before_records < len(records_after):
            record = records_after[before_records]
            evidence["checks"]["mock_request_count"] = _check_entry("passed")
            evidence["upstream"] = {
                "available": True,
                "record_index": before_records,
                "request": _summarize_upstream_record(record),
                "http_response_unavailable": True,
            }
        else:
            evidence["checks"]["mock_request_count"] = _check_entry(
                "failed", f"expected one mock request, got {delta_after}",
            )
            evidence["upstream"] = {
                "available": False,
                "reason": "http_request_failed_duplicate_or_unexpected_requests",
                "mock_requests_delta": delta_after,
            }
        mark_not_run([
            "response_content_type", "response_json", "response_envelope", "response_model",
            "response_usage", "response_content_shape", "response_terminal", "tool_use_contract",
            "router_selected_model", "router_decision", "router_response_path", "mock_path",
            "mock_x_api_key_present", "mock_x_api_key_fingerprint", "mock_provider_model",
            "mock_body_model", "messages_transit", "tools_transit", "tool_choice_transit",
        ], detail="HTTP request failed")
        evidence["errors"].append(str(first_error))
        raise first_error from exc

    evidence["router_response"] = {
        "status": status,
        "content_type": headers.get("content-type"),
        "selected_model": headers.get("x-vsr-selected-model"),
        "selected_decision": headers.get("x-vsr-selected-decision"),
        "response_path": headers.get("x-vsr-response-path"),
        "observed": summarize_messages_response(raw),
    }
    record_check("http_status", lambda: _check_http_status(status, label))
    record_check("response_content_type", lambda: assert_content_type(headers, False, label))

    payload: dict[str, Any] | None = None
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        parse_detail = "invalid Messages JSON response"
    else:
        parse_detail = None if isinstance(parsed, dict) else "Messages response JSON is not an object"
    if parse_detail is not None:
        evidence["checks"]["response_json"] = _check_entry("failed", parse_detail)
        if first_error is None:
            first_error = AssertionError(f"{label}: {parse_detail}")
        mark_not_run([
            "response_envelope", "response_model", "response_usage", "response_content_shape",
            "response_terminal", "tool_use_contract",
        ], detail="response JSON unavailable")
    else:
        payload = parsed
        evidence["checks"]["response_json"] = _check_entry("passed")
        record_check("response_envelope", lambda: _check_response_envelope(payload, label))
        record_check("response_model", lambda: _check_response_model(payload, provider_model, label))
        record_check("response_usage", lambda: _check_response_usage(payload, label))
        record_check("response_content_shape", lambda: _check_response_content_shape(payload, label))

    records_after, log_error_after = _read_records_safe(mock_log)
    after_records = len(records_after) if records_after is not None else None
    evidence["mock_requests_after"] = after_records
    delta = (
        after_records - before_records
        if after_records is not None and before_records is not None else None
    )
    evidence["mock_requests_delta"] = delta
    if log_error_after:
        evidence["mock_log_error_after"] = log_error_after

    record = None
    upstream_body = None
    contract = None
    if log_error_before or log_error_after:
        detail = log_error_after or log_error_before
        evidence["checks"]["mock_log"] = _check_entry("failed", detail)
        if first_error is None:
            first_error = AssertionError(f"{label}: mock request log unreadable: {detail}")
        evidence["upstream"] = {"available": False, "reason": "mock_log_unreadable"}
    elif before_records is None or after_records is None:
        evidence["checks"]["mock_log"] = _check_entry("failed", "mock request log unavailable")
        if first_error is None:
            first_error = AssertionError(f"{label}: mock request log unavailable")
        evidence["upstream"] = {"available": False, "reason": "mock_log_unavailable"}
    elif after_records < before_records:
        detail = f"mock request log shortened from {before_records} to {after_records}"
        evidence["checks"]["mock_request_count"] = _check_entry("failed", detail)
        if first_error is None:
            first_error = AssertionError(f"{label}: {detail}")
        evidence["upstream"] = {"available": False, "reason": "log_shortened"}
    elif delta == 0:
        detail = "expected one mock request, got 0"
        evidence["checks"]["mock_request_count"] = _check_entry("failed", detail)
        if first_error is None:
            first_error = AssertionError(f"{label}: {detail}")
        evidence["upstream"] = {"available": False, "reason": "no_new_request"}
    elif delta is not None and delta > 1:
        detail = f"expected one mock request, got {delta}"
        evidence["checks"]["mock_request_count"] = _check_entry("failed", detail)
        if first_error is None:
            first_error = AssertionError(f"{label}: {detail}")
        new_records = records_after[before_records:after_records]
        evidence["upstream"] = {
            "available": False,
            "reason": "duplicate_or_unexpected_requests",
            "new_request_summaries": [
                _summarize_upstream_record(item) for item in new_records[:8]
            ],
        }
    elif delta == 1:
        evidence["checks"]["mock_request_count"] = _check_entry("passed")
        record = records_after[before_records]
        evidence["upstream"] = {
            "available": True,
            "record_index": before_records,
            "request": _summarize_upstream_record(record),
        }
        raw_upstream_body = record.get("body")
        if isinstance(raw_upstream_body, dict):
            upstream_body = raw_upstream_body
            contract = _independent_messages_contract(upstream_body)
            evidence["expected_terminal_from_upstream"] = _redact_contract(contract)
            upstream_choice = evidence["upstream"]["request"]["tool_choice"]
            evidence["router_tool_choice"] = {
                "client_present": client_tool_choice_present,
                "upstream_present": upstream_choice["present"],
                "router_materialized": (not client_tool_choice_present) and upstream_choice["present"],
            }
        else:
            detail = "mock request body is not an object"
            evidence["checks"]["upstream_body"] = _check_entry("failed", detail)
            if first_error is None:
                first_error = AssertionError(f"{label}: {detail}")
            evidence["upstream"]["available"] = False
            evidence["upstream"]["reason"] = "invalid_upstream_body"
    else:
        evidence["checks"]["mock_request_count"] = _check_entry("failed", "mock request delta unavailable")
        if first_error is None:
            first_error = AssertionError(f"{label}: mock request delta unavailable")
        evidence["upstream"] = {"available": False, "reason": "delta_unavailable"}

    if record is not None and upstream_body is not None:
        try:
            tool_choice_info = validate_tool_choice_transit(body, upstream_body, label)
        except AssertionError as exc:
            evidence["tool_choice_transit"] = {"status": "failed", "error": str(exc)}
            evidence["checks"]["tool_choice_transit"] = _check_entry("failed", str(exc))
            if first_error is None:
                first_error = exc
        else:
            evidence["tool_choice_transit"] = tool_choice_info
            evidence["checks"]["tool_choice_transit"] = _check_entry(
                "passed",
                f"client={tool_choice_info['client']['semantic']} "
                f"upstream={tool_choice_info['upstream']['semantic']}",
            )
    elif record is not None:
        evidence["checks"]["tool_choice_transit"] = _check_entry(
            "insufficient_evidence", "upstream request body unavailable",
        )

    if payload is not None:
        if contract is None:
            evidence["checks"]["response_terminal"] = _check_entry(
                "insufficient_evidence", "upstream request not uniquely associated",
            )
            evidence["checks"]["tool_use_contract"] = _check_entry(
                "insufficient_evidence", "upstream request not uniquely associated",
            )
        else:
            record_check("response_terminal", lambda: _check_response_terminal(payload, contract, label))
            if contract["kind"] == "tool_use":
                record_check(
                    "tool_use_contract",
                    lambda: _check_tool_use_contract(payload, upstream_body, contract, label),
                )
            else:
                evidence["checks"]["tool_use_contract"] = _check_entry("not_run", "text terminal expected")
    else:
        mark_not_run(["response_terminal", "tool_use_contract"], detail="response JSON unavailable")

    if status is None:
        mark_not_run(["router_selected_model", "router_decision", "router_response_path"], detail="no HTTP response")
    else:
        record_check("router_selected_model", lambda: _check_selected_model(headers, expected, label))
        record_check("router_decision", lambda: _check_decision(headers, expected, label))
        record_check("router_response_path", lambda: _check_response_path(headers, label))

    record_check_names = [
        "mock_path", "mock_x_api_key_present", "mock_x_api_key_fingerprint",
        "mock_provider_model", "mock_body_model", "messages_transit", "tools_transit",
        "tool_choice_transit",
    ]
    if record is None:
        mark_not_run(
            record_check_names,
            status="insufficient_evidence" if delta is None else "not_run",
            detail="no uniquely associated mock request",
        )
    else:
        record_check("mock_path", lambda: _check_record_path(record, label))
        record_check("mock_x_api_key_present", lambda: _check_x_api_key_present(record, label))
        record_check("mock_x_api_key_fingerprint", lambda: _check_x_api_key_fingerprint(record, label))
        record_check("mock_provider_model", lambda: _check_record_model(record, provider_model, label))
        record_check("mock_body_model", lambda: _check_body_model(record, provider_model, label))
        record_check("tools_transit", lambda: assert_messages_tools_transit(record, body, label))
        transit_result = evaluate_messages_transit(record, body["messages"], label)
        evidence["messages_transit"] = transit_result
        if transit_result["status"] == "semantic_mismatch":
            mismatch = transit_result.get("first_mismatch") or {}
            detail = mismatch.get("message") or f"{label}: Messages history changed in transit"
            evidence["checks"]["messages_transit"] = _check_entry("failed", detail)
            if first_error is None:
                first_error = AssertionError(detail)
        else:
            evidence["checks"]["messages_transit"] = _check_entry(
                "passed", transit_result["status"],
            )

    if first_error is not None:
        evidence["errors"].append(str(first_error))
        raise first_error
    incomplete = [
        name for name, item in evidence["checks"].items()
        if item.get("status") != "passed"
        and not (name == "tool_use_contract" and item.get("status") == "not_run")
    ]
    if incomplete:
        error = AssertionError(f"{label}: evidence checks incomplete: {', '.join(incomplete)}")
        evidence["errors"].append(str(error))
        raise error

    upstream_summary = evidence.get("upstream", {}).get("request", {})
    response_kind = contract["kind"]
    tool_use_summary = None
    content_types: list[str] = []
    if payload is not None and isinstance(payload.get("content"), list):
        for block in payload["content"]:
            if isinstance(block, dict):
                block_type = block.get("type")
                content_types.append(block_type if isinstance(block_type, str) else type(block_type).__name__)
                if block_type == "tool_use" and tool_use_summary is None:
                    tool_use_summary = _summarize_tool_use_block(block)
    checks = evidence["checks"]

    def _check_passed(*names: str) -> bool:
        return all(checks.get(name, {}).get("status") == "passed" for name in names)

    return {
        "case_id": label,
        "group": case.get("group"),
        "category": case.get("category"),
        "held_out": bool(case.get("held_out", False)),
        "profile": "messages",
        "policy": policy,
        "requested_model": case["requested_model"],
        "expected_logical_model": expected["logical_model"],
        "expected_decisions": list(expected["acceptable_decisions"]),
        "selected_model": headers.get("x-vsr-selected-model"),
        "decision": headers.get("x-vsr-selected-decision"),
        "response_path": headers.get("x-vsr-response-path"),
        "provider_model": record["model"],
        "mock_path": record["path"],
        "mock_requests_delta": delta,
        "auth_ok": _check_passed("mock_x_api_key_present", "mock_x_api_key_fingerprint"),
        "transit_ok": checks.get("messages_transit", {}).get("status") == "passed",
        "tools_transit_ok": checks.get("tools_transit", {}).get("status") == "passed",
        "tool_choice_transit_ok": checks.get("tool_choice_transit", {}).get("status") == "passed",
        "stop_reason": payload.get("stop_reason"),
        "terminal_reason": payload.get("stop_reason"),
        "response_kind": response_kind,
        "content_types": content_types,
        "usage_ok": checks.get("response_usage", {}).get("status") == "passed",
        "request_has_tools": client_request["has_tools"],
        "client_tool_choice": client_request["tool_choice"],
        "upstream_tool_choice": upstream_summary.get("tool_choice"),
        "router_materialized_tool_choice": evidence.get("router_tool_choice", {}).get("router_materialized"),
        "tool_choice_transit": evidence.get("tool_choice_transit"),
        "messages_transit_status": evidence.get("messages_transit", {}).get("status"),
        "strict_shape_equal": evidence.get("messages_transit", {}).get("strict_shape_equal"),
        "equivalent_after_tool_result_split": evidence.get("messages_transit", {}).get(
            "equivalent_after_tool_result_split"
        ),
        "tool_result_split": evidence.get("messages_transit", {}).get("split_messages"),
        "expected_message_count": evidence.get("messages_transit", {}).get("expected_message_count"),
        "actual_message_count": evidence.get("messages_transit", {}).get("actual_message_count"),
        "client_messages": client_request.get("messages"),
        "upstream_messages": upstream_summary.get("messages"),
        "mock_tool_use": response_kind == "tool_use",
        "tool_use": tool_use_summary,
        "expected_terminal_kind": response_kind,
        "evidence": evidence,
        "status": "PASS",
    }


def new_matrix_state(cases: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "expected_cases": len(cases),
        "expected_case_ids": [case["case_id"] for case in cases],
        "completed": [],
        "completed_case_ids": [],
        "failed": [],
        "failed_case_ids": [],
        "not_run": [case["case_id"] for case in cases],
        "current": None,
    }


def run_dev_matrix(
    port: int, mock_log: Path, policy: str, profile: str,
    progress: dict[str, Any] | None = None, ledger: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    cases = dev_cases_for_protocol(load_dev_cases(), profile)
    if len({case["case_id"] for case in cases}) != len(cases):
        raise AssertionError("dev matrix contains duplicate case_id values")
    runner = run_dev_case_messages if profile == "messages" else run_dev_case
    rows: list[dict[str, Any]] = []
    matrix = new_matrix_state(cases) if progress is not None else None
    if progress is not None:
        progress["stage"] = "dev_matrix"
        progress["matrix"] = matrix
    for index, case in enumerate(cases):
        trace: dict[str, Any] = {}
        expected = policy_expectation(case, policy)
        before_records = len(read_records(mock_log))
        if matrix is not None:
            matrix["current"] = {
                "case_id": case["case_id"],
                "case_index": index,
                "category": case.get("category"),
                "group": case.get("group"),
                "expected": expected,
                "mock_requests_before": before_records,
            }
        entry: dict[str, Any] = {
            "stage": "dev_matrix",
            "case_id": case["case_id"],
            "case_index": index,
            "group": case.get("group"),
            "category": case.get("category"),
            "mock_requests_before": before_records,
            "expected_logical_model": expected["logical_model"],
            "expected_provider_model": PROVIDER_MODELS[expected["logical_model"]],
            "expected_decisions": list(expected["acceptable_decisions"]),
        }
        if ledger is not None:
            ledger.append(entry)
        try:
            if runner is run_dev_case_messages:
                row = runner(port, case, policy, mock_log, trace=trace, case_index=index)
            else:
                row = runner(port, case, policy, mock_log, trace=trace)
        except Exception as exc:
            records_after: list[dict[str, Any]] | None = None
            log_error: str | None = None
            try:
                raw_records = read_records(mock_log)
                if isinstance(raw_records, list) and all(isinstance(item, dict) for item in raw_records):
                    records_after = raw_records
                else:
                    log_error = "mock request log contains non-mapping records"
            except Exception as read_exc:
                log_error = f"{type(read_exc).__name__}: {read_exc}"
            delta = len(records_after) - before_records if records_after is not None else None
            entry["status"] = "FAIL"
            entry["error_type"] = type(exc).__name__
            entry["error"] = str(exc)
            entry["mock_requests_after"] = len(records_after) if records_after is not None else None
            entry["mock_requests_delta"] = delta
            if delta == 1 and records_after is not None and 0 <= before_records < len(records_after):
                record = records_after[before_records]
                record_body = record.get("body") if isinstance(record.get("body"), dict) else {}
                entry["provider_model"] = record.get("model")
                entry["body_model"] = record_body.get("model")
                entry["path"] = record.get("path")
                entry["x_api_key_present"] = bool(record.get("x_api_key_present"))
                entry["x_api_key_fingerprint_match"] = record.get("x_api_key_sha256") == EXPECTED_API_KEY_SHA256
                entry["upstream_available"] = True
            else:
                entry["upstream_available"] = False
                if delta is not None and delta != 1:
                    entry["upstream_reason"] = f"mock_requests_delta={delta}"
                elif log_error:
                    entry["upstream_reason"] = log_error
                else:
                    entry["upstream_reason"] = "no uniquely associated request"
            if matrix is not None:
                current = matrix["current"]
                current["trace"] = trace
                current["evidence"] = trace.get("evidence")
                current["error_type"] = type(exc).__name__
                current["error"] = str(exc)
                current["mock_requests_after"] = len(records_after) if records_after is not None else None
                current["mock_requests_delta"] = delta
                current["upstream_available"] = entry["upstream_available"]
                if log_error:
                    current["mock_log_error"] = log_error
                if entry["upstream_available"]:
                    current["upstream_record"] = {
                        "path": entry.get("path"),
                        "model": entry.get("provider_model"),
                        "x_api_key_present": entry.get("x_api_key_present"),
                        "x_api_key_fingerprint_match": entry.get("x_api_key_fingerprint_match"),
                    }
                matrix["failed"] = [current]
                matrix["failed_case_ids"] = [case["case_id"]]
                matrix["not_run"] = [item["case_id"] for item in cases[index + 1:]]
                matrix["mock_requests_after"] = len(records_after) if records_after is not None else None
            raise
        else:
            evidence = row.get("evidence", {}) if isinstance(row, dict) else {}
            delta = evidence.get("mock_requests_delta", row.get("mock_requests_delta") if isinstance(row, dict) else None)
            after = evidence.get("mock_requests_after")
            if after is None and delta is not None:
                after = before_records + delta
            entry["status"] = "PASS"
            entry["mock_requests_after"] = after
            entry["mock_requests_delta"] = delta
            entry["provider_model"] = row.get("provider_model") if isinstance(row, dict) else None
            upstream_evidence = evidence.get("upstream", {}) if isinstance(evidence, dict) else {}
            request_summary = upstream_evidence.get("request", {}) if isinstance(upstream_evidence, dict) else {}
            if not isinstance(request_summary, dict):
                request_summary = {}
            entry["body_model"] = request_summary.get("body_model")
            entry["path"] = (
                request_summary.get("path")
                if request_summary.get("path") is not None
                else (row.get("mock_path") if isinstance(row, dict) else None)
            )
            entry["x_api_key_present"] = request_summary.get("x_api_key_present")
            entry["x_api_key_fingerprint_match"] = request_summary.get("x_api_key_fingerprint_match")
            entry["authorization_present"] = request_summary.get("authorization_present")
            entry["authorization_fingerprint_match"] = request_summary.get("authorization_fingerprint_match")
            entry["upstream_available"] = bool(upstream_evidence.get("available")) if upstream_evidence else None
            rows.append(row)
            if matrix is not None:
                matrix["completed"].append(row)
                matrix["completed_case_ids"].append(case["case_id"])
                matrix["failed"] = []
                matrix["failed_case_ids"] = []
                matrix["not_run"] = [item["case_id"] for item in cases[index + 1:]]
                matrix["current"] = None
    if matrix is not None:
        matrix["not_run"] = []
    return {"cases": len(rows), "rows": rows}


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


def fetch_mock_stats(port: int, timeout: float = 5.0) -> dict[str, Any]:
    with urlopen(f"http://127.0.0.1:{port}/stats", timeout=timeout) as response:
        payload = json.load(response)
    if not isinstance(payload, dict):
        raise ValueError("mock /stats response is not an object")
    return payload


def verify_mock_stats_initial(stats: Any, budget: int) -> None:
    if not isinstance(stats, dict):
        raise AssertionError("mock /stats initial snapshot is unavailable")
    if stats.get("enforcement") != "hard":
        raise AssertionError(f"mock POST enforcement is not hard: {stats.get('enforcement')!r}")
    if stats.get("hard_limit") != budget:
        raise AssertionError(f"mock hard limit {stats.get('hard_limit')!r} != {budget}")
    if stats.get("accepted_requests") != 0 or stats.get("rejected_requests") != 0:
        raise AssertionError(
            f"mock POST counters are not zero before requests: "
            f"accepted={stats.get('accepted_requests')!r} rejected={stats.get('rejected_requests')!r}"
        )


def build_request_accounting(
    records: list[dict[str, Any]] | None,
    ledger: list[dict[str, Any]],
    *,
    profile: str,
    policy: str,
    run_id: str,
    expected_budget: int | None,
    expected_base_requests: int | None,
    expected_matrix_cases: int | None,
    stats_initial: Any,
    stats_final: Any,
    records_error: str | None = None,
    stats_final_error: str | None = None,
) -> dict[str, Any]:
    accounting: dict[str, Any] = {
        "run_id": run_id,
        "profile": profile,
        "policy": policy,
        "expected_post_budget": expected_budget,
        "expected_base_requests": expected_base_requests,
        "expected_matrix_cases": expected_matrix_cases,
        "stats_initial": stats_initial,
        "stats_final": stats_final,
        "stats_final_error": stats_final_error,
        "records_error": records_error,
        "accepted_post_observed": len(records) if records is not None else None,
        "rejected_post_observed": stats_final.get("rejected_requests") if isinstance(stats_final, dict) else None,
        "provider_model_counts": {},
        "path_counts": {},
        "base_entries": 0,
        "matrix_entries": 0,
        "base_provider_model_counts": {},
        "matrix_provider_model_counts": {},
        "base_expected_provider_counts": {},
        "matrix_expected_provider_counts": {},
        "ledger": ledger,
        "unattributed_requests": None,
        "anomalies": [],
    }
    anomalies: list[str] = accounting["anomalies"]
    if records is None:
        anomalies.append("mock_request_log_unavailable")
        return accounting
    provider_counts: Counter = Counter()
    path_counts: Counter = Counter()
    for index, record in enumerate(records):
        model = record.get("model")
        path = record.get("path")
        if not isinstance(model, str) or model not in MOCK_PROVIDER_MODELS:
            anomalies.append(f"unknown_provider_model_at_index_{index}")
            provider_counts[str(model)] += 1
        else:
            provider_counts[model] += 1
        if not isinstance(path, str):
            anomalies.append(f"missing_path_at_index_{index}")
        else:
            path_counts[path] += 1
    accounting["provider_model_counts"] = dict(provider_counts)
    accounting["path_counts"] = dict(path_counts)
    base_entries = [entry for entry in ledger if entry.get("stage") == "base_messages"]
    matrix_entries = [entry for entry in ledger if entry.get("stage") == "dev_matrix"]
    accounting["base_entries"] = len(base_entries)
    accounting["matrix_entries"] = len(matrix_entries)
    accounting["base_provider_model_counts"] = dict(Counter(
        entry.get("provider_model") for entry in base_entries if entry.get("provider_model") is not None
    ))
    accounting["matrix_provider_model_counts"] = dict(Counter(
        entry.get("provider_model") for entry in matrix_entries if entry.get("provider_model") is not None
    ))
    accounting["base_expected_provider_counts"] = dict(Counter(
        entry.get("expected_provider_model") for entry in base_entries
    ))
    accounting["matrix_expected_provider_counts"] = dict(Counter(
        entry.get("expected_provider_model") for entry in matrix_entries
    ))
    expected_cursor = 0
    attributed = 0
    seen_cases: set[str] = set()
    for position, entry in enumerate(ledger):
        before = entry.get("mock_requests_before")
        after = entry.get("mock_requests_after")
        delta = entry.get("mock_requests_delta")
        label = entry.get("case_id") or entry.get("label") or f"entry_{position}"
        if not isinstance(before, int) or not isinstance(after, int) or not isinstance(delta, int):
            anomalies.append(f"incomplete_boundary:{label}")
            continue
        if before != expected_cursor:
            anomalies.append(f"boundary_gap_or_overlap:{label}:before={before}:expected={expected_cursor}")
        if delta < 0 or after != before + delta:
            anomalies.append(f"invalid_delta:{label}")
        if delta != 1:
            anomalies.append(f"unexpected_request_count:{label}:delta={delta}")
        if after > len(records):
            anomalies.append(f"boundary_out_of_range:{label}:after={after}:records={len(records)}")
        attributed += max(delta, 0)
        expected_cursor = after
        if entry.get("stage") == "dev_matrix":
            case_id = entry.get("case_id")
            if not isinstance(case_id, str):
                anomalies.append("matrix_entry_missing_case_id")
            elif case_id in seen_cases:
                anomalies.append(f"duplicate_matrix_case:{case_id}")
            else:
                seen_cases.add(case_id)
            if (
                entry.get("provider_model") is not None
                and entry.get("expected_provider_model") is not None
                and entry.get("provider_model") != entry.get("expected_provider_model")
            ):
                anomalies.append(f"provider_model_mismatch:{case_id}")
            if entry.get("path") != "/step_plan/v1/messages":
                anomalies.append(f"unexpected_path:{case_id}:{entry.get('path')}")
        elif entry.get("stage") == "base_messages":
            if (
                entry.get("provider_model") is not None
                and entry.get("expected_provider_model") is not None
                and entry.get("provider_model") != entry.get("expected_provider_model")
            ):
                anomalies.append(f"base_provider_model_mismatch:{label}")
            if entry.get("path") != "/step_plan/v1/messages":
                anomalies.append(f"unexpected_path:{label}:{entry.get('path')}")
    accounting["unattributed_requests"] = len(records) - attributed
    if accounting["unattributed_requests"] != 0:
        anomalies.append(f"unattributed_requests:{accounting['unattributed_requests']}")
    expected_counts: Counter = Counter()
    for entry in ledger:
        expected_provider = entry.get("expected_provider_model")
        if isinstance(expected_provider, str):
            expected_counts[expected_provider] += 1
    if ledger and provider_counts != expected_counts:
        anomalies.append(
            f"provider_totals_mismatch:actual={dict(provider_counts)}:expected={dict(expected_counts)}"
        )
    if expected_budget is not None:
        if len(records) != expected_budget:
            anomalies.append(f"accepted_post_count_mismatch:{len(records)}!={expected_budget}")
        if expected_base_requests is not None and len(base_entries) != expected_base_requests:
            anomalies.append(f"base_entry_count_mismatch:{len(base_entries)}!={expected_base_requests}")
        if expected_matrix_cases is not None and len(matrix_entries) != expected_matrix_cases:
            anomalies.append(f"matrix_entry_count_mismatch:{len(matrix_entries)}!={expected_matrix_cases}")
    if isinstance(stats_final, dict):
        if stats_final.get("enforcement") != "hard":
            anomalies.append("final_stats_enforcement_not_hard")
        if expected_budget is not None and stats_final.get("hard_limit") != expected_budget:
            anomalies.append(f"final_stats_hard_limit_mismatch:{stats_final.get('hard_limit')}")
        if stats_final.get("accepted_requests") != len(records):
            anomalies.append(
                f"stats_accepted_mismatch:{stats_final.get('accepted_requests')}!={len(records)}"
            )
        if stats_final.get("rejected_requests") != 0:
            anomalies.append(f"rejected_requests:{stats_final.get('rejected_requests')}")
    else:
        anomalies.append("final_stats_unavailable")
    if isinstance(stats_initial, dict):
        if stats_initial.get("enforcement") != "hard":
            anomalies.append("initial_stats_enforcement_not_hard")
        if expected_budget is not None and stats_initial.get("hard_limit") != expected_budget:
            anomalies.append("initial_stats_hard_limit_mismatch")
        if stats_initial.get("accepted_requests") != 0 or stats_initial.get("rejected_requests") != 0:
            anomalies.append("initial_stats_nonzero")
    else:
        anomalies.append("initial_stats_unavailable")
    return accounting


def verify_messages_accounting(accounting: dict[str, Any]) -> None:
    anomalies = accounting.get("anomalies") or []
    if anomalies:
        raise AssertionError(
            "Messages request accounting failed: " + "; ".join(str(item) for item in anomalies[:12])
        )


_LOGICAL_MODELS = ("step5", "step37-flash")
_MODEL_LABELS = {"step5": "step5", "step37-flash": "flash"}
_MATRIX_RESULT_STATUSES = ("PASS", "FAIL", "NOT_RUN")
_ROUTE_CHECKS = frozenset({"router_selected_model", "router_decision"})
_PROTOCOL_CHECKS = frozenset({
    "request_build", "http_status", "response_content_type", "response_json",
    "response_envelope", "response_model", "response_usage", "response_content_shape",
    "response_terminal", "tool_use_contract", "router_response_path", "mock_log",
    "mock_request_count", "upstream_body", "mock_path", "mock_x_api_key_present",
    "mock_x_api_key_fingerprint", "mock_provider_model", "mock_body_model",
    "messages_transit", "tools_transit", "tool_choice_transit",
})
_CANDIDATE_KEYWORD_SIGNALS = ("dev-provided", "dev-light-task", "dev-guard")
_CANDIDATE_DECISIONS = ("step5-long-context-flash", "step5-long-context-dev", "flash-dev-light")
_BASE_KEYWORD_SIGNALS = ("step5-complex", "step5-history", "flash-simple")
_BASE_DECISIONS = (
    "step5-complex", "step5-long-history", "step5-history",
    "step5-tool-loop", "flash-simple", "step5-default",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_matrix_result_status(item: Any, arm: str, case_id: str | None = None) -> str:
    if not isinstance(item, dict):
        raise AssertionError(f"{arm} result {case_id!r} must be an object")
    resolved_case_id = item.get("case_id") if case_id is None else case_id
    if not isinstance(resolved_case_id, str) or not resolved_case_id:
        raise AssertionError(f"{arm} result case_id is invalid")
    if "status" not in item:
        raise AssertionError(f"{arm} result {resolved_case_id}: missing status")
    status = item.get("status")
    if not isinstance(status, str) or status not in _MATRIX_RESULT_STATUSES:
        raise AssertionError(f"{arm} result {resolved_case_id}: invalid status {status!r}")
    return status


def validate_matrix_statistics(
    stats: Any, error: Any, cases: list[dict[str, Any]] | None,
    matrix: Any, policy: str,
) -> dict[str, Any]:
    if error:
        raise AssertionError(f"Messages matrix statistics failed: {error}")
    if stats is None:
        raise AssertionError("Messages matrix statistics are unavailable")
    if not isinstance(stats, dict):
        raise AssertionError(
            f"Messages matrix statistics must be an object, got {type(stats).__name__}"
        )
    if not isinstance(cases, list) or not cases:
        raise AssertionError("Messages matrix statistics require fixture cases")
    if stats.get("policy") != policy:
        raise AssertionError(
            f"Messages matrix statistics policy mismatch: {stats.get('policy')!r} != {policy!r}"
        )
    digest = fixture_digest(cases)
    if stats.get("fixture_digest") != digest:
        raise AssertionError("Messages matrix statistics fixture digest mismatch")
    if not isinstance(matrix, dict):
        raise AssertionError("Messages matrix progress is unavailable for statistics validation")
    expected_total = len(cases)
    for field in ("total", "executed", "passed", "failed", "not_run"):
        value = stats.get(field)
        if type(value) is not int or value < 0:
            raise AssertionError(f"Messages matrix statistics {field} is invalid")
    if stats["total"] != expected_total:
        raise AssertionError(
            f"Messages matrix statistics total {stats['total']} != {expected_total}"
        )
    if stats["executed"] != stats["passed"] + stats["failed"]:
        raise AssertionError("Messages matrix statistics executed != passed + failed")
    if stats["executed"] + stats["not_run"] != stats["total"]:
        raise AssertionError("Messages matrix statistics partition does not sum to total")
    completed = matrix.get("completed")
    failed = matrix.get("failed")
    not_run = matrix.get("not_run")
    if not all(isinstance(value, list) for value in (completed, failed, not_run)):
        raise AssertionError("Messages matrix progress lists are invalid")
    if stats["passed"] != len(completed):
        raise AssertionError(
            f"Messages matrix statistics passed {stats['passed']} != completed {len(completed)}"
        )
    if stats["failed"] != len(failed):
        raise AssertionError(
            f"Messages matrix statistics failed {stats['failed']} != failed {len(failed)}"
        )
    if stats["not_run"] != len(not_run):
        raise AssertionError(
            f"Messages matrix statistics not_run {stats['not_run']} != not_run {len(not_run)}"
        )
    all_bucket = stats.get("all")
    if not isinstance(all_bucket, dict):
        raise AssertionError("Messages matrix statistics all bucket is missing")
    for field in ("total", "executed", "passed", "failed", "not_run"):
        if all_bucket.get(field) != stats.get(field):
            raise AssertionError(f"Messages matrix statistics all.{field} mismatch")
    anomalies = stats.get("anomalies")
    if not isinstance(anomalies, list):
        raise AssertionError("Messages matrix statistics anomalies must be a list")
    if anomalies:
        raise AssertionError(
            "Messages matrix statistics contain anomalies: "
            + "; ".join(str(item) for item in anomalies[:8])
        )
    return stats


def fixture_digest(cases: list[dict[str, Any]]) -> str:
    return _sha256_canonical(cases)


def dev_case_metadata(case: dict[str, Any]) -> dict[str, Any]:
    messages = case.get("messages")
    has_tool_history = isinstance(messages, list) and any(
        isinstance(message, dict) and message.get("role") == "tool" for message in messages
    )
    requested = case.get("requested_model")
    return {
        "case_id": case["case_id"],
        "category": case.get("category"),
        "group": case.get("group"),
        "requested_model": requested,
        "auto_only": requested == "step-router",
        "explicit_or_legacy": requested != "step-router",
        "allow_flash": bool(case.get("allow_flash", False)),
        "must_step5": bool(case.get("must_step5", False)),
        "held_out": bool(case.get("held_out", False)),
        "tool_history_continuation": has_tool_history,
        "has_optional_tools": isinstance(case.get("optional_tools"), list) and bool(case.get("optional_tools")),
    }


def _matrix_result_entry(case: dict[str, Any], policy: str) -> dict[str, Any]:
    expected = policy_expectation(case, policy)
    entry = dev_case_metadata(case)
    entry.update({
        "policy": policy,
        "expected_logical_model": expected.get("logical_model"),
        "expected_decisions": list(expected.get("acceptable_decisions") or []),
        "selected_model": None,
        "decision": None,
        "provider_model": None,
        "response_kind": None,
        "stop_reason": None,
        "request_has_tools": None,
        "mock_tool_use": None,
        "router_materialized_tool_choice": None,
        "messages_transit_status": None,
        "strict_shape_equal": None,
        "equivalent_after_tool_result_split": None,
        "tool_choice_transit_ok": None,
        "auth_ok": None,
        "transit_ok": None,
        "tools_transit_ok": None,
        "usage_ok": None,
        "mock_requests_delta": None,
        "route_matches_expected": None,
        "failure_category": None,
        "error": None,
        "failed_checks": [],
    })
    return entry


def _classify_failure(selected_model: Any, decision: Any, expected: dict[str, Any], failed_checks: list[str]) -> str:
    acceptable = expected.get("acceptable_decisions") or []
    model_conflict = (
        selected_model is not None and selected_model != expected.get("logical_model")
    )
    decision_conflict = decision is not None and decision not in acceptable
    if model_conflict or decision_conflict:
        return "route_mismatch"
    if any(name in _PROTOCOL_CHECKS or name in _ROUTE_CHECKS for name in failed_checks):
        return "transport_or_protocol_failure"
    if failed_checks:
        return "other_check_failure"
    return "unclassified_failure"


def results_from_matrix_progress(
    cases: list[dict[str, Any]], matrix: Any, policy: str,
) -> dict[str, Any]:
    if policy not in ("baseline", "lightweight-dev"):
        raise AssertionError(f"unknown policy {policy!r}")
    if not isinstance(cases, list) or not cases:
        raise AssertionError("fixture cases are required")
    case_ids = [case.get("case_id") for case in cases]
    if any(not isinstance(cid, str) or not cid for cid in case_ids):
        raise AssertionError("fixture case_id values must be non-empty strings")
    if len(set(case_ids)) != len(case_ids):
        raise AssertionError("fixture contains duplicate case_id values")
    if not isinstance(matrix, dict):
        raise AssertionError("matrix progress is unavailable")
    if matrix.get("expected_case_ids") != case_ids:
        raise AssertionError("matrix expected_case_ids do not match fixture cases")
    completed = matrix.get("completed")
    completed_ids = matrix.get("completed_case_ids")
    failed = matrix.get("failed")
    failed_ids = matrix.get("failed_case_ids")
    not_run = matrix.get("not_run")
    for name, value in (
        ("completed", completed), ("completed_case_ids", completed_ids),
        ("failed", failed), ("failed_case_ids", failed_ids), ("not_run", not_run),
    ):
        if not isinstance(value, list):
            raise AssertionError(f"matrix {name} must be a list")
    if len(completed) != len(completed_ids):
        raise AssertionError("matrix completed rows and ids differ in length")
    if len(failed) != len(failed_ids):
        raise AssertionError("matrix failed rows and ids differ in length")
    if [row.get("case_id") if isinstance(row, dict) else None for row in completed] != completed_ids:
        raise AssertionError("matrix completed rows do not match completed_case_ids")
    if [row.get("case_id") if isinstance(row, dict) else None for row in failed] != failed_ids:
        raise AssertionError("matrix failed rows do not match failed_case_ids")
    all_seen = completed_ids + failed_ids + not_run
    if any(not isinstance(cid, str) or not cid for cid in all_seen):
        raise AssertionError("matrix case ids must be non-empty strings")
    if len(all_seen) != len(set(all_seen)):
        raise AssertionError("matrix case id sets overlap or contain duplicates")
    unknown = set(all_seen) - set(case_ids)
    if unknown:
        raise AssertionError(f"matrix contains unknown case ids: {sorted(unknown)[:8]}")
    missing = set(case_ids) - set(all_seen)
    if missing:
        raise AssertionError(f"matrix is missing case ids: {sorted(missing)[:8]}")
    expected_cases = matrix.get("expected_cases")
    if expected_cases is not None and expected_cases != len(cases):
        raise AssertionError("matrix expected_cases does not match fixture count")
    completed_map = {row["case_id"]: row for row in completed}
    failed_map = {row["case_id"]: row for row in failed}
    not_run_set = set(not_run)
    results: list[dict[str, Any]] = []
    for case in cases:
        case_id = case["case_id"]
        expected = policy_expectation(case, policy)
        entry = _matrix_result_entry(case, policy)
        if case_id in completed_map:
            row = completed_map[case_id]
            if not isinstance(row, dict):
                raise AssertionError(f"completed row {case_id} must be an object")
            if row.get("status") != "PASS":
                raise AssertionError(f"completed row {case_id} status must be PASS")
            if row.get("policy") not in (None, policy):
                raise AssertionError(f"completed row {case_id} policy mismatch")
            selected = row.get("selected_model")
            decision = row.get("decision")
            route_ok = (
                selected == expected.get("logical_model")
                and decision in (expected.get("acceptable_decisions") or [])
            )
            entry.update({
                "status": "PASS",
                "selected_model": selected,
                "decision": decision,
                "provider_model": row.get("provider_model"),
                "response_kind": row.get("response_kind"),
                "stop_reason": row.get("stop_reason"),
                "request_has_tools": row.get("request_has_tools"),
                "mock_tool_use": row.get("mock_tool_use"),
                "router_materialized_tool_choice": row.get("router_materialized_tool_choice"),
                "messages_transit_status": row.get("messages_transit_status"),
                "strict_shape_equal": row.get("strict_shape_equal"),
                "equivalent_after_tool_result_split": row.get("equivalent_after_tool_result_split"),
                "tool_choice_transit_ok": row.get("tool_choice_transit_ok"),
                "auth_ok": row.get("auth_ok"),
                "transit_ok": row.get("transit_ok"),
                "tools_transit_ok": row.get("tools_transit_ok"),
                "usage_ok": row.get("usage_ok"),
                "mock_requests_delta": row.get("mock_requests_delta"),
                "route_matches_expected": route_ok,
            })
        elif case_id in failed_map:
            current = failed_map[case_id]
            if not isinstance(current, dict):
                raise AssertionError(f"failed entry {case_id} must be an object")
            evidence = current.get("evidence")
            if not isinstance(evidence, dict):
                trace = current.get("trace")
                evidence = trace.get("evidence") if isinstance(trace, dict) else None
            evidence = evidence if isinstance(evidence, dict) else {}
            router_response = evidence.get("router_response")
            router_response = router_response if isinstance(router_response, dict) else {}
            upstream = evidence.get("upstream")
            upstream = upstream if isinstance(upstream, dict) else {}
            request_summary = upstream.get("request")
            request_summary = request_summary if isinstance(request_summary, dict) else {}
            selected = router_response.get("selected_model")
            decision = router_response.get("selected_decision")
            provider_model = request_summary.get("model")
            if provider_model is None:
                upstream_record = current.get("upstream_record")
                if isinstance(upstream_record, dict):
                    provider_model = upstream_record.get("model")
            checks = evidence.get("checks")
            checks = checks if isinstance(checks, dict) else {}
            failed_checks = sorted(
                name for name, item in checks.items()
                if isinstance(item, dict) and item.get("status") == "failed"
            )
            route_ok: bool | None
            if selected is None or decision is None:
                route_ok = None
            else:
                route_ok = (
                    selected == expected.get("logical_model")
                    and decision in (expected.get("acceptable_decisions") or [])
                )
            entry.update({
                "status": "FAIL",
                "selected_model": selected,
                "decision": decision,
                "provider_model": provider_model,
                "route_matches_expected": route_ok,
                "failure_category": _classify_failure(selected, decision, expected, failed_checks),
                "error": current.get("error"),
                "failed_checks": failed_checks,
            })
        elif case_id in not_run_set:
            entry["status"] = "NOT_RUN"
        else:
            raise AssertionError(f"matrix case {case_id} has no status")
        results.append(entry)
    return {
        "policy": policy,
        "fixture_digest": fixture_digest(cases),
        "expected_cases": len(cases),
        "completed": len(completed_ids),
        "failed": len(failed_ids),
        "not_run": len(not_run),
        "results": results,
    }


def compute_matrix_statistics(
    cases: list[dict[str, Any]], policy: str, results_doc: dict[str, Any],
) -> dict[str, Any]:
    if policy not in ("baseline", "lightweight-dev"):
        raise AssertionError(f"unknown policy {policy!r}")
    if not isinstance(results_doc, dict):
        raise AssertionError("matrix results document is required")
    if results_doc.get("policy") != policy:
        raise AssertionError("matrix results policy mismatch")
    digest = fixture_digest(cases)
    if results_doc.get("fixture_digest") != digest:
        raise AssertionError("matrix results fixture digest mismatch")
    results = results_doc.get("results")
    if not isinstance(results, list) or len(results) != len(cases):
        raise AssertionError("matrix results must cover every fixture case")
    result_ids = [item.get("case_id") if isinstance(item, dict) else None for item in results]
    if len(set(result_ids)) != len(result_ids):
        raise AssertionError("matrix results contain duplicate case_id values")
    case_ids = [case["case_id"] for case in cases]
    if set(result_ids) != set(case_ids):
        raise AssertionError("matrix results case ids do not match fixture")
    by_id: dict[str, dict[str, Any]] = {}
    for item in results:
        validate_matrix_result_status(item, policy)
        by_id[item["case_id"]] = item
    other_policy = "lightweight-dev" if policy == "baseline" else "baseline"

    def bucket_stats(subset: list[dict[str, Any]]) -> dict[str, Any]:
        total = len(subset)
        items = [by_id[case["case_id"]] for case in subset]
        passed = sum(1 for item in items if item.get("status") == "PASS")
        failed = sum(1 for item in items if item.get("status") == "FAIL")
        not_run = sum(1 for item in items if item.get("status") == "NOT_RUN")
        executed_items = [item for item in items if item.get("status") in {"PASS", "FAIL"}]
        executed = len(executed_items)
        if executed == 0:
            status = "NOT_RUN" if total > 0 else "EMPTY"
            actual_flash = actual_step5 = actual_other = None
            executed_rate = not_run_rate = None
        else:
            status = "OBSERVED"
            actual_flash = sum(1 for item in executed_items if item.get("selected_model") == "step37-flash")
            actual_step5 = sum(1 for item in executed_items if item.get("selected_model") == "step5")
            actual_other = executed - actual_flash - actual_step5
            executed_rate = round(executed / total, 4) if total else None
            not_run_rate = round(not_run / total, 4) if total else None
        expected_step5 = sum(
            1 for case in subset if policy_expectation(case, policy).get("logical_model") == "step5"
        )
        return {
            "total": total,
            "status": status,
            "executed": executed,
            "passed": passed,
            "failed": failed,
            "not_run": not_run,
            "executed_rate": executed_rate,
            "not_run_rate": not_run_rate,
            "actual_step5": actual_step5,
            "actual_flash": actual_flash,
            "actual_other": actual_other,
            "expected_step5": expected_step5,
            "expected_flash": total - expected_step5,
            "case_ids": [case["case_id"] for case in subset],
        }

    all_bucket = bucket_stats(cases)
    auto_cases = [case for case in cases if case.get("requested_model") == "step-router"]
    explicit_cases = [case for case in cases if case.get("requested_model") != "step-router"]
    allow_cases = [case for case in cases if case.get("allow_flash")]
    must_cases = [case for case in cases if case.get("must_step5")]
    held_cases = [case for case in cases if case.get("held_out")]
    tool_cases = [case for case in cases if dev_case_metadata(case)["tool_history_continuation"]]
    tools_declared_cases = [
        case for case in cases if dev_case_metadata(case)["has_optional_tools"]
    ]
    allow_bucket = bucket_stats(allow_cases)
    allow_executed = [
        case for case in allow_cases
        if by_id[case["case_id"]].get("status") in {"PASS", "FAIL"}
    ]
    if allow_executed:
        other_expected_flash = [
            case for case in allow_executed
            if policy_expectation(case, other_policy).get("logical_model") == "step37-flash"
        ]
        other_expected_step5 = [
            case for case in allow_executed
            if policy_expectation(case, other_policy).get("logical_model") == "step5"
        ]
        allow_bucket.update({
            "other_policy": other_policy,
            "other_policy_expected_flash_executed": len(other_expected_flash),
            "other_policy_expected_step5_executed": len(other_expected_step5),
            "actual_step5_other_policy_expected_flash": sum(
                1 for case in other_expected_flash
                if by_id[case["case_id"]].get("selected_model") == "step5"
            ),
            "actual_step5_other_policy_expected_step5": sum(
                1 for case in other_expected_step5
                if by_id[case["case_id"]].get("selected_model") == "step5"
            ),
            "actual_flash_other_policy_expected_flash": sum(
                1 for case in other_expected_flash
                if by_id[case["case_id"]].get("selected_model") == "step37-flash"
            ),
            "actual_flash_other_policy_expected_step5": sum(
                1 for case in other_expected_step5
                if by_id[case["case_id"]].get("selected_model") == "step37-flash"
            ),
        })
    else:
        allow_bucket.update({
            "other_policy": other_policy,
            "other_policy_expected_flash_executed": None,
            "other_policy_expected_step5_executed": None,
            "actual_step5_other_policy_expected_flash": None,
            "actual_step5_other_policy_expected_step5": None,
            "actual_flash_other_policy_expected_flash": None,
            "actual_flash_other_policy_expected_step5": None,
        })
    allow_bucket["other_policy_expected_flash_static"] = sum(
        1 for case in allow_cases
        if policy_expectation(case, other_policy).get("logical_model") == "step37-flash"
    )
    must_bucket = bucket_stats(must_cases)
    must_executed = [
        case for case in must_cases
        if by_id[case["case_id"]].get("status") in {"PASS", "FAIL"}
    ]
    must_downgrades = [
        case["case_id"] for case in must_executed
        if by_id[case["case_id"]].get("selected_model") == "step37-flash"
    ]
    must_unobserved = [
        case["case_id"] for case in must_executed
        if by_id[case["case_id"]].get("selected_model") not in _LOGICAL_MODELS
    ]
    must_bucket.update({
        "error_downgrade_case_ids": (
            must_downgrades if must_executed and not must_unobserved else None
        ),
        "error_downgrade_count": (
            len(must_downgrades) if must_executed and not must_unobserved else None
        ),
        "unobserved_model_case_ids": must_unobserved if must_executed else None,
    })
    held_bucket = bucket_stats(held_cases)
    held_bucket["coverage_rate"] = held_bucket["executed_rate"]
    tool_bucket = bucket_stats(tool_cases)
    tool_executed = [
        case for case in tool_cases
        if by_id[case["case_id"]].get("status") in {"PASS", "FAIL"}
    ]
    tool_bucket["non_step5_case_ids"] = (
        [
            case["case_id"] for case in tool_executed
            if by_id[case["case_id"]].get("selected_model") != "step5"
        ] if tool_executed else None
    )
    tool_bucket["all_observed_step5"] = (
        all(by_id[case["case_id"]].get("selected_model") == "step5" for case in tool_executed)
        if tool_executed else None
    )
    tools_bucket = bucket_stats(tools_declared_cases)
    tools_executed = [
        case for case in tools_declared_cases
        if by_id[case["case_id"]].get("status") in {"PASS", "FAIL"}
    ]
    if tools_executed:
        tools_items = [by_id[case["case_id"]] for case in tools_executed]
        tools_bucket.update({
            "mock_tool_use_count": sum(1 for item in tools_items if item.get("mock_tool_use") is True),
            "text_terminal_count": sum(1 for item in tools_items if item.get("response_kind") == "text"),
            "tool_use_terminal_count": sum(1 for item in tools_items if item.get("response_kind") == "tool_use"),
            "request_has_tools_count": sum(1 for item in tools_items if item.get("request_has_tools") is True),
            "router_materialized_tool_choice_count": sum(
                1 for item in tools_items if item.get("router_materialized_tool_choice") is True
            ),
        })
    else:
        tools_bucket.update({
            "mock_tool_use_count": None,
            "text_terminal_count": None,
            "tool_use_terminal_count": None,
            "request_has_tools_count": None,
            "router_materialized_tool_choice_count": None,
        })
    categories: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        categories.setdefault(str(case.get("category")), []).append(case)
    by_category = {
        category: bucket_stats(subset) for category, subset in sorted(categories.items())
    }
    groups: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        groups.setdefault(str(case.get("group") or "original"), []).append(case)
    by_group = {
        group: bucket_stats(subset) for group, subset in sorted(groups.items())
    }
    failed_results = [item for item in results if item.get("status") == "FAIL"]
    route_mismatch_ids = [
        item["case_id"] for item in failed_results if item.get("failure_category") == "route_mismatch"
    ]
    protocol_ids = [
        item["case_id"] for item in failed_results
        if item.get("failure_category") == "transport_or_protocol_failure"
    ]
    other_failure_ids = [
        item["case_id"] for item in failed_results
        if item.get("failure_category") not in {"route_mismatch", "transport_or_protocol_failure"}
    ]
    anomalies: list[str] = []
    for item in results:
        status = item.get("status")
        if status not in {"PASS", "FAIL", "NOT_RUN"}:
            anomalies.append(f"invalid_result_status:{item.get('case_id')}:{status}")
        if status == "PASS" and item.get("route_matches_expected") is not True:
            anomalies.append(f"pass_row_route_mismatch:{item.get('case_id')}")
        if status == "PASS" and item.get("selected_model") not in _LOGICAL_MODELS:
            anomalies.append(f"pass_row_unknown_model:{item.get('case_id')}:{item.get('selected_model')}")
    return {
        "policy": policy,
        "fixture_digest": digest,
        "total": all_bucket["total"],
        "executed": all_bucket["executed"],
        "passed": all_bucket["passed"],
        "failed": all_bucket["failed"],
        "not_run": all_bucket["not_run"],
        "all": all_bucket,
        "auto_only": bucket_stats(auto_cases),
        "explicit_or_legacy": bucket_stats(explicit_cases),
        "allow_flash": allow_bucket,
        "must_step5": must_bucket,
        "held_out": held_bucket,
        "tool_history_continuation": tool_bucket,
        "tools_declared": tools_bucket,
        "by_category": by_category,
        "by_group": by_group,
        "route_mismatch_case_ids": route_mismatch_ids,
        "route_mismatch_count": len(route_mismatch_ids) if all_bucket["executed"] else None,
        "transport_or_protocol_failure_case_ids": protocol_ids,
        "transport_or_protocol_failure_count": len(protocol_ids) if all_bucket["executed"] else None,
        "other_failure_case_ids": other_failure_ids,
        "other_failure_count": len(other_failure_ids) if all_bucket["executed"] else None,
        "failed_case_ids": [item["case_id"] for item in failed_results],
        "not_run_case_ids": [
            item["case_id"] for item in results if item.get("status") == "NOT_RUN"
        ],
        "anomalies": anomalies,
    }


def compute_policy_transitions(
    baseline_cases: list[dict[str, Any]], baseline_results: dict[str, Any],
    candidate_cases: list[dict[str, Any]], candidate_results: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(baseline_results, dict) or not isinstance(candidate_results, dict):
        raise AssertionError("baseline and candidate results documents are required")
    if baseline_results.get("policy") != "baseline":
        raise AssertionError("baseline results must come from baseline policy")
    if candidate_results.get("policy") != "lightweight-dev":
        raise AssertionError("candidate results must come from lightweight-dev policy")
    baseline_digest = fixture_digest(baseline_cases)
    candidate_digest = fixture_digest(candidate_cases)
    if baseline_digest != candidate_digest:
        raise AssertionError("baseline and candidate fixture digests differ")
    if baseline_results.get("fixture_digest") != baseline_digest:
        raise AssertionError("baseline results fixture digest mismatch")
    if candidate_results.get("fixture_digest") != candidate_digest:
        raise AssertionError("candidate results fixture digest mismatch")

    def index_results(document: dict[str, Any], label: str) -> dict[str, dict[str, Any]]:
        results = document.get("results")
        if not isinstance(results, list):
            raise AssertionError(f"{label} results must be a list")
        indexed: dict[str, dict[str, Any]] = {}
        for item in results:
            if not isinstance(item, dict):
                raise AssertionError(f"{label} result must be an object")
            case_id = item.get("case_id")
            if not isinstance(case_id, str) or not case_id:
                raise AssertionError(f"{label} result case_id is invalid")
            if case_id in indexed:
                raise AssertionError(f"{label} results contain duplicate case_id {case_id!r}")
            validate_matrix_result_status(item, label, case_id)
            indexed[case_id] = item
        return indexed

    baseline_index = index_results(baseline_results, "baseline")
    candidate_index = index_results(candidate_results, "candidate")
    case_ids = [case["case_id"] for case in baseline_cases]
    if len(set(case_ids)) != len(case_ids):
        raise AssertionError("baseline fixture contains duplicate case_id values")
    if set(baseline_index) != set(case_ids):
        raise AssertionError("baseline results case ids do not match fixture")
    if set(candidate_index) != set(case_ids):
        raise AssertionError("candidate results case ids do not match fixture")
    transitions = {"step5->step5": 0, "step5->flash": 0, "flash->step5": 0, "flash->flash": 0}
    unpaired: list[dict[str, Any]] = []
    paired = 0
    baseline_flash = 0
    candidate_flash = 0
    for case_id in case_ids:
        baseline_item = baseline_index[case_id]
        candidate_item = candidate_index[case_id]
        baseline_status = validate_matrix_result_status(baseline_item, "baseline", case_id)
        candidate_status = validate_matrix_result_status(candidate_item, "candidate", case_id)
        baseline_model = (
            baseline_item.get("selected_model")
            if baseline_status in {"PASS", "FAIL"} else None
        )
        candidate_model = (
            candidate_item.get("selected_model")
            if candidate_status in {"PASS", "FAIL"} else None
        )
        reasons: list[str] = []
        if baseline_status == "NOT_RUN":
            reasons.append("baseline_not_run")
        if candidate_status == "NOT_RUN":
            reasons.append("candidate_not_run")
        if baseline_status in {"PASS", "FAIL"} and baseline_model not in _LOGICAL_MODELS:
            reasons.append("baseline_actual_model_unavailable")
        if candidate_status in {"PASS", "FAIL"} and candidate_model not in _LOGICAL_MODELS:
            reasons.append("candidate_actual_model_unavailable")
        if reasons:
            unpaired.append({
                "case_id": case_id,
                "reasons": reasons,
                "baseline_status": baseline_status,
                "candidate_status": candidate_status,
                "baseline_model": baseline_model,
                "candidate_model": candidate_model,
            })
            continue
        paired += 1
        baseline_label = _MODEL_LABELS.get(baseline_model)
        candidate_label = _MODEL_LABELS.get(candidate_model)
        if baseline_label is None or candidate_label is None:
            raise AssertionError(
                f"unexpected logical model label: baseline={baseline_model!r} candidate={candidate_model!r}"
            )
        transitions[f"{baseline_label}->{candidate_label}"] += 1
        if baseline_label == "flash":
            baseline_flash += 1
        if candidate_label == "flash":
            candidate_flash += 1
    status = "OBSERVED" if paired > 0 else "NOT_RUN"
    return {
        "status": status,
        "fixture_digest": baseline_digest,
        "baseline_total": len(case_ids),
        "candidate_total": len(case_ids),
        "paired_count": paired if paired > 0 else 0,
        "unpaired_count": len(unpaired),
        "unpaired": unpaired,
        "transitions": transitions if paired > 0 else {key: None for key in transitions},
        "baseline_flash_in_paired": baseline_flash if paired > 0 else None,
        "candidate_flash_in_paired": candidate_flash if paired > 0 else None,
        "net_flash_change": (candidate_flash - baseline_flash) if paired > 0 else None,
    }


def _canonical_endpoint_summary(endpoint: Any) -> dict[str, Any]:
    if not isinstance(endpoint, str) or not endpoint:
        return {"valid": False, "type": type(endpoint).__name__}
    parts = urlsplit(endpoint)
    host = parts.hostname
    if host == "host.docker.internal":
        host_kind = "host.docker.internal"
    elif host in {"127.0.0.1", "localhost", "::1"}:
        host_kind = "loopback"
    else:
        host_kind = "other"
    return {
        "valid": True,
        "scheme": parts.scheme or None,
        "host_kind": host_kind,
        "path": parts.path or None,
        "has_port": parts.port is not None,
    }


def _policy_provider_summary(config: dict[str, Any]) -> dict[str, Any]:
    providers = config.get("providers")
    if not isinstance(providers, dict):
        raise AssertionError("rendered config providers must be a mapping")
    models = providers.get("models")
    if not isinstance(models, list) or not models:
        raise AssertionError("rendered config providers.models must be a non-empty list")
    summary_models = []
    for model in models:
        if not isinstance(model, dict):
            raise AssertionError("provider model must be a mapping")
        refs = model.get("backend_refs")
        if not isinstance(refs, list) or not refs:
            raise AssertionError("provider model backend_refs must be a non-empty list")
        summary_refs = []
        for ref in refs:
            if not isinstance(ref, dict):
                raise AssertionError("backend_ref must be a mapping")
            auth = ref.get("auth")
            auth_summary = None
            if isinstance(auth, dict):
                auth_summary = {
                    "keys": sorted(str(key) for key in auth.keys()),
                    "header": auth.get("header"),
                    "prefix": auth.get("prefix"),
                    "api_key_env": auth.get("api_key_env"),
                }
            summary_refs.append({
                "name": ref.get("name"),
                "provider": ref.get("provider"),
                "endpoint": _canonical_endpoint_summary(ref.get("endpoint")),
                "protocol": ref.get("protocol"),
                "weight": ref.get("weight"),
                "auth": auth_summary,
            })
        capabilities = model.get("capabilities")
        summary_models.append({
            "name": model.get("name"),
            "provider_model_id": model.get("provider_model_id"),
            "api_format": model.get("api_format"),
            "capabilities": list(capabilities) if isinstance(capabilities, list) else capabilities,
            "backend_refs": summary_refs,
        })
    summary_models.sort(key=lambda item: str(item.get("name")))
    defaults = providers.get("defaults")
    return {
        "defaults": defaults if isinstance(defaults, dict) else defaults,
        "models": summary_models,
    }


def _policy_listener_summary(config: dict[str, Any]) -> list[dict[str, Any]]:
    listeners = config.get("listeners")
    if not isinstance(listeners, list) or not listeners:
        raise AssertionError("rendered config listeners must be a non-empty list")
    summary = []
    for listener in listeners:
        if not isinstance(listener, dict):
            raise AssertionError("listener must be a mapping")
        apis = listener.get("apis")
        summary.append({
            "name": listener.get("name"),
            "address": listener.get("address"),
            "timeout": listener.get("timeout"),
            "apis": sorted(str(key) for key in apis.keys()) if isinstance(apis, dict) else None,
        })
    return summary


def build_policy_identity(
    template_path: Path, rendered_path: Path, policy: str, profile: str,
) -> dict[str, Any]:
    import yaml

    if policy not in ("baseline", "lightweight-dev"):
        raise AssertionError(f"unknown policy {policy!r}")
    template_path = Path(template_path)
    rendered_path = Path(rendered_path)
    if not template_path.is_file():
        raise AssertionError("router template is missing")
    if not rendered_path.is_file():
        raise AssertionError("rendered router config is missing")
    config = yaml.safe_load(rendered_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise AssertionError("rendered router config must be a mapping")
    recipes = config.get("recipes")
    if not isinstance(recipes, list):
        raise AssertionError("rendered router config recipes must be a list")
    native = next(
        (item for item in recipes if isinstance(item, dict) and item.get("name") == "native-routing"),
        None,
    )
    if native is None:
        raise AssertionError("native-routing recipe is missing from rendered config")
    signals = native.get("signals")
    signals = signals if isinstance(signals, dict) else {}
    keywords = signals.get("keywords")
    keyword_names = [
        rule.get("name") for rule in (keywords if isinstance(keywords, list) else [])
        if isinstance(rule, dict) and isinstance(rule.get("name"), str)
    ]
    decisions = native.get("decisions")
    decision_names: list[str] = []
    decision_priorities: dict[str, int] = {}
    for decision in (decisions if isinstance(decisions, list) else []):
        if not isinstance(decision, dict):
            raise AssertionError("native recipe decision must be a mapping")
        name = decision.get("name")
        priority = decision.get("priority")
        if not isinstance(name, str) or not name:
            raise AssertionError("native recipe decision name must be a non-empty string")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise AssertionError("native recipe decision priority must be an integer")
        if name in decision_priorities:
            raise AssertionError(f"duplicate native recipe decision {name!r}")
        decision_names.append(name)
        decision_priorities[name] = priority
    entrypoints = config.get("entrypoints")
    if not isinstance(entrypoints, list) or not entrypoints:
        raise AssertionError("rendered router config entrypoints must be a non-empty list")
    entrypoint_summary = []
    entrypoint_models: set[str] = set()
    for entry in entrypoints:
        if not isinstance(entry, dict):
            raise AssertionError("entrypoint must be a mapping")
        names = entry.get("model_names")
        if not isinstance(names, list) or any(not isinstance(name, str) or not name for name in names):
            raise AssertionError("entrypoint model_names must be a list of non-empty strings")
        entrypoint_models.update(names)
        entrypoint_summary.append({
            "recipe": entry.get("recipe"),
            "model_names": sorted(names),
            "default": bool(entry.get("default", False)),
        })
    entrypoint_summary.sort(key=lambda item: (str(item.get("recipe")), item.get("model_names") or []))
    overlay_path = (
        ROOT / "config" / "policies" / f"{policy}.yaml" if policy != "baseline" else None
    )
    overlay_sha = None
    if overlay_path is not None:
        if not overlay_path.is_file():
            raise AssertionError("routing policy overlay is missing")
        overlay_sha = _sha256_file(overlay_path)
    return {
        "policy": policy,
        "profile": profile,
        "template_file": template_path.name,
        "template_sha256": _sha256_file(template_path),
        "overlay_file": overlay_path.name if overlay_path is not None else None,
        "overlay_sha256": overlay_sha,
        "rendered_sha256": _sha256_file(rendered_path),
        "native_recipe_sha256": _sha256_canonical(native),
        "keyword_signal_names": keyword_names,
        "decision_names": decision_names,
        "decision_priorities": decision_priorities,
        "entrypoint_model_names": sorted(entrypoint_models),
        "entrypoints": entrypoint_summary,
        "provider_models": _policy_provider_summary(config),
        "listeners": _policy_listener_summary(config),
        "base_keyword_signals_present": [
            name for name in _BASE_KEYWORD_SIGNALS if name in keyword_names
        ],
        "base_decisions_present": [
            name for name in _BASE_DECISIONS if name in decision_names
        ],
        "candidate_keyword_signals_present": [
            name for name in _CANDIDATE_KEYWORD_SIGNALS if name in keyword_names
        ],
        "candidate_decisions_present": [
            name for name in _CANDIDATE_DECISIONS if name in decision_names
        ],
    }


def verify_policy_identity(identity: dict[str, Any], policy: str) -> None:
    if policy not in ("baseline", "lightweight-dev"):
        raise AssertionError(f"unknown policy {policy!r}")
    if not isinstance(identity, dict):
        raise AssertionError("policy identity must be a mapping")
    if identity.get("policy") != policy:
        raise AssertionError("policy identity does not match requested policy")
    if identity.get("profile") != "messages":
        raise AssertionError("policy identity profile must be messages")
    template_path = ROOT / "config" / "router.yaml"
    if not template_path.is_file():
        raise AssertionError("router template is missing")
    if identity.get("template_sha256") != _sha256_file(template_path):
        raise AssertionError("policy identity template digest does not match config/router.yaml")
    keyword_names = identity.get("keyword_signal_names")
    decision_names = identity.get("decision_names")
    if not isinstance(keyword_names, list) or not isinstance(decision_names, list):
        raise AssertionError("policy identity signals and decisions must be lists")
    missing_keywords = [name for name in _BASE_KEYWORD_SIGNALS if name not in keyword_names]
    if missing_keywords:
        raise AssertionError(f"policy identity missing base keyword signals: {missing_keywords}")
    missing_decisions = [name for name in _BASE_DECISIONS if name not in decision_names]
    if missing_decisions:
        raise AssertionError(f"policy identity missing base decisions: {missing_decisions}")
    candidate_keywords = [name for name in _CANDIDATE_KEYWORD_SIGNALS if name in keyword_names]
    candidate_decisions = [name for name in _CANDIDATE_DECISIONS if name in decision_names]
    if policy == "baseline":
        if identity.get("overlay_sha256") is not None:
            raise AssertionError("baseline policy identity must not include a candidate overlay")
        if candidate_keywords or candidate_decisions:
            raise AssertionError("baseline policy identity contains candidate signals or decisions")
    else:
        overlay_path = ROOT / "config" / "policies" / "lightweight-dev.yaml"
        if not overlay_path.is_file():
            raise AssertionError("lightweight-dev overlay is missing")
        if identity.get("overlay_sha256") != _sha256_file(overlay_path):
            raise AssertionError("lightweight-dev overlay digest mismatch")
        missing_kw = [name for name in _CANDIDATE_KEYWORD_SIGNALS if name not in keyword_names]
        missing_dec = [name for name in _CANDIDATE_DECISIONS if name not in decision_names]
        if missing_kw or missing_dec:
            raise AssertionError(
                "lightweight-dev policy identity missing candidate signals or decisions: "
                f"signals={missing_kw} decisions={missing_dec}"
            )
    priorities = identity.get("decision_priorities")
    if not isinstance(priorities, dict) or len(priorities) != len(decision_names):
        raise AssertionError("policy identity decision priorities are incomplete")
    providers = identity.get("provider_models")
    if not isinstance(providers, dict) or not isinstance(providers.get("models"), list):
        raise AssertionError("policy identity provider models are missing")
    provider_names = sorted(
        model.get("name") for model in providers["models"] if isinstance(model, dict)
    )
    if provider_names != ["step37-flash", "step5"]:
        raise AssertionError(f"policy identity provider models unexpected: {provider_names}")
    for model in providers["models"]:
        if model.get("api_format") != "messages":
            raise AssertionError("policy identity provider api_format must be messages")
        if not isinstance(model.get("provider_model_id"), str) or not model["provider_model_id"]:
            raise AssertionError("policy identity provider_model_id must be non-empty")
        refs = model.get("backend_refs")
        if not isinstance(refs, list) or not refs:
            raise AssertionError("policy identity backend_refs are missing")
        for ref in refs:
            auth = ref.get("auth") if isinstance(ref, dict) else None
            if not isinstance(auth, dict):
                raise AssertionError("policy identity backend auth is missing")
            if auth.get("header") != "x-api-key" or auth.get("api_key_env") != "STEP_PLAN_API_KEY":
                raise AssertionError("policy identity backend auth contract changed")
            endpoint = ref.get("endpoint")
            if not isinstance(endpoint, dict) or not endpoint.get("valid"):
                raise AssertionError("policy identity backend endpoint is invalid")
            if endpoint.get("scheme") != "http" or endpoint.get("path") != "/step_plan/v1":
                raise AssertionError("policy identity backend endpoint contract changed")
    expected_models = {
        "step-router", "step-5-explicit", "step-3.7-flash-explicit",
        "step-router-v2", "vllm-sr/auto", "stepthesis/step5", "stepthesis/step37-flash",
    }
    entrypoint_names = identity.get("entrypoint_model_names")
    if not isinstance(entrypoint_names, list) or not expected_models.issubset(set(entrypoint_names)):
        raise AssertionError("policy identity entrypoint model names are incomplete")
    listeners = identity.get("listeners")
    if not isinstance(listeners, list) or not any(
        isinstance(listener, dict) and "messages" in (listener.get("apis") or [])
        for listener in listeners
    ):
        raise AssertionError("policy identity listener does not expose Messages API")


def main(profile: str = "openai", policy: str = "baseline", evidence_dir: Path | None = None) -> int:
    if profile not in {"openai", "messages"}:
        raise ValueError("profile must be openai or messages")
    router.resolve_policy(policy)
    if evidence_dir is not None:
        evidence_dir = Path(evidence_dir)
        evidence_dir.mkdir(parents=True, exist_ok=True)
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        print("Docker daemon unavailable", file=sys.stderr)
        return 2
    run_id = uuid.uuid4().hex
    container_name = f"step-router-mock-{run_id[:12]}"
    mock_port = free_port()
    router_port = free_port()
    mock = None
    progress: dict[str, Any] = {
        "profile": profile,
        "policy": policy,
        "run_id": run_id,
        "container": container_name,
        "router_image": router.IMAGE,
        "stage": "docker_check",
        "matrix": None,
        "request_ledger": [],
        "mock_post_budget": None,
        "mock_stats_initial": None,
        "mock_stats_final": None,
        "request_accounting": None,
        "policy_identity": None,
        "matrix_statistics": None,
        "cleanup_ok": None,
        "mock_stopped": None,
    }
    ledger: list[dict[str, Any]] = progress["request_ledger"]
    messages_cases: list[dict[str, Any]] | None = None
    expected_messages_budget: int | None = None
    try:
        if profile == "messages":
            messages_cases = dev_cases_for_protocol(load_dev_cases(), "messages")
            expected_messages_budget = MESSAGES_BASE_REQUEST_COUNT + len(messages_cases)
            progress["mock_post_budget"] = expected_messages_budget
            progress["expected_base_requests"] = MESSAGES_BASE_REQUEST_COUNT
            progress["expected_matrix_cases"] = len(messages_cases)
            progress["matrix"] = new_matrix_state(messages_cases)
            if expected_messages_budget != MESSAGES_EXPECTED_POST_BUDGET:
                raise AssertionError(
                    f"Messages POST budget must be {MESSAGES_EXPECTED_POST_BUDGET}, "
                    f"got {expected_messages_budget}"
                )
        with tempfile.TemporaryDirectory(prefix="step-router-integration-") as tmp:
            temp = Path(tmp)
            config_dir = temp / "config"
            results_dir = temp / "results"
            config_dir.mkdir()
            results_dir.mkdir()
            mock_log = results_dir / "mock-requests.jsonl"
            mock_command = [
                sys.executable, str(ROOT / "scripts" / "mock_step_plan.py"),
                "--port", str(mock_port), "--record", str(mock_log),
            ]
            if profile == "messages":
                mock_command.extend(["--max-requests", str(expected_messages_budget)])
            mock = subprocess.Popen(
                mock_command,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            container_started = False
            cleanup_ok = True
            try:
                progress["stage"] = "mock_health"
                wait_http(f"http://127.0.0.1:{mock_port}/health", 15)
                if profile == "messages":
                    progress["stage"] = "mock_stats_initial"
                    stats_initial = fetch_mock_stats(mock_port)
                    progress["mock_stats_initial"] = stats_initial
                    verify_mock_stats_initial(stats_initial, expected_messages_budget)
                env = {
                    "STEP_PLAN_BASE_URL": f"http://host.docker.internal:{mock_port}/step_plan/v1",
                    "STEP_PLAN_PROTOCOL": "http",
                    "STEP_PLAN_API_KEY": "validation-only",
                    "STEP5_MODEL_ID": "mock-step-5",
                    "STEP37_FLASH_MODEL_ID": "mock-flash",
                    "STEPTHESIS_ROUTER_BASE_URL": f"http://127.0.0.1:{router_port}/v1",
                }
                progress["stage"] = "render_config"
                rendered = router.render_config(
                    ROOT / "config" / "router.yaml", config_dir / "router.runtime.yaml", env,
                    profile=profile, policy=policy,
                )
                router.validate_rendered_backends(rendered, env["STEP_PLAN_BASE_URL"])
                rendered_text = rendered.read_text(encoding="utf-8")
                if "debug: any" in rendered_text:
                    raise AssertionError("production template enables debug: any")
                if profile == "messages":
                    progress["stage"] = "policy_identity"
                    policy_identity = build_policy_identity(
                        ROOT / "config" / "router.yaml", rendered, policy, profile,
                    )
                    verify_policy_identity(policy_identity, policy)
                    progress["policy_identity"] = policy_identity
                progress["stage"] = "start_router"
                container_started = True
                if router.start_router(
                    env,
                    container_name,
                    config_dir=config_dir,
                    template_path=ROOT / "config" / "router.yaml",
                    host_port=router_port,
                    labels={OWNER_LABEL: run_id},
                    profile=profile,
                    policy=policy,
                    pull="never",
                ) != 0:
                    raise AssertionError("router startup failed")
                progress["stage"] = "wait_models"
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
                dev_matrix = None
                if profile == "messages":
                    progress["stage"] = "messages_checks"
                    messages_checks = run_messages_checks(router_port, mock_log, ledger=ledger)
                    progress["messages_checks"] = messages_checks
                    dev_matrix = run_dev_matrix(
                        router_port, mock_log, policy, profile, progress=progress, ledger=ledger,
                    )
                else:
                    progress["stage"] = "openai_checks"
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
                    progress["routing_cases_completed"] = len(matrix)
                    dev_matrix = run_dev_matrix(router_port, mock_log, policy, profile, progress=progress)
                progress["stage"] = "post_checks"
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
                    "policy": policy,
                    "mock_post_budget": expected_messages_budget,
                    "models": sorted(expected_models),
                    "router_integration": {
                        "scope": "semantic_router_container_with_local_mock_upstream",
                        "mock_upstream_requests": len(requests),
                    },
                    "routing_cases": len(matrix) if matrix is not None else None,
                    "routing_matrix": matrix,
                    "dev_matrix": dev_matrix,
                    "tool_loop": tool_loop,
                    "stream_checks": stream_checks,
                    "messages_checks": messages_checks,
                    "connectivity": report["summary"] if report is not None else None,
                    "cache_mock": cache_mock,
                    "request_accounting": None,
                    "policy_identity": progress.get("policy_identity"),
                    "matrix_statistics": progress.get("matrix_statistics"),
                }
            finally:
                try:
                    if container_started:
                        cleanup_ok = router.cleanup_owned_container(container_name, OWNER_LABEL, run_id)
                finally:
                    progress["cleanup_ok"] = cleanup_ok
                    if profile == "messages":
                        try:
                            try:
                                progress["mock_stats_final"] = fetch_mock_stats(mock_port)
                            except Exception as stats_exc:
                                progress["mock_stats_final_error"] = f"{type(stats_exc).__name__}: {stats_exc}"
                            try:
                                final_records = read_records(mock_log)
                                if not isinstance(final_records, list) or any(
                                    not isinstance(item, dict) for item in final_records
                                ):
                                    raise ValueError("mock request log contains non-mapping records")
                                records_error = None
                            except Exception as read_exc:
                                final_records = None
                                records_error = f"{type(read_exc).__name__}: {read_exc}"
                            progress["request_accounting"] = build_request_accounting(
                                final_records,
                                ledger,
                                profile=profile,
                                policy=policy,
                                run_id=run_id,
                                expected_budget=expected_messages_budget,
                                expected_base_requests=MESSAGES_BASE_REQUEST_COUNT,
                                expected_matrix_cases=(
                                    len(messages_cases) if messages_cases is not None else None
                                ),
                                stats_initial=progress.get("mock_stats_initial"),
                                stats_final=progress.get("mock_stats_final"),
                                records_error=records_error,
                                stats_final_error=progress.get("mock_stats_final_error"),
                            )
                        except Exception as accounting_exc:
                            progress["request_accounting_error"] = (
                                f"{type(accounting_exc).__name__}: {accounting_exc}"
                            )
                        if messages_cases is not None and progress.get("matrix") is not None:
                            try:
                                matrix_results = results_from_matrix_progress(
                                    messages_cases, progress["matrix"], policy,
                                )
                                progress["matrix_statistics"] = compute_matrix_statistics(
                                    messages_cases, policy, matrix_results,
                                )
                            except Exception as stats_exc:
                                progress["matrix_statistics_error"] = (
                                    f"{type(stats_exc).__name__}: {stats_exc}"
                                )
                    if mock is not None:
                        try:
                            mock.terminate()
                        finally:
                            try:
                                mock.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                mock.kill()
                                mock.wait()
                    progress["mock_stopped"] = True
            if not cleanup_ok:
                raise AssertionError("router container cleanup failed")
            if profile == "messages":
                accounting = progress.get("request_accounting")
                report_payload["request_accounting"] = accounting
                report_payload["policy_identity"] = progress.get("policy_identity")
                report_payload["matrix_statistics"] = validate_matrix_statistics(
                    progress.get("matrix_statistics"),
                    progress.get("matrix_statistics_error"),
                    messages_cases,
                    progress.get("matrix"),
                    policy,
                )
                if not isinstance(accounting, dict):
                    raise AssertionError("Messages request accounting is unavailable")
                verify_messages_accounting(accounting)
            if evidence_dir is not None:
                report_file = evidence_dir / f"report-{profile}-{policy}-{run_id}.json"
                report_file.write_text(json.dumps(report_payload, ensure_ascii=False, indent=2), encoding="utf-8")
                report_payload["evidence_file"] = str(report_file)
            print(json.dumps(report_payload, ensure_ascii=False, indent=2))
            return 0
    except Exception as exc:
        failure: dict[str, Any] = {
            "status": "failed",
            "error": type(exc).__name__,
            "detail": str(exc),
            "progress": progress,
        }
        if evidence_dir is not None:
            failure_file = evidence_dir / f"failure-{profile}-{policy}-{run_id}.json"
            failure["evidence_file"] = str(failure_file)
            failure_file.write_text(json.dumps(failure, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(failure, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["openai", "messages"], default="openai")
    parser.add_argument("--policy", choices=list(router.POLICIES), default="baseline")
    parser.add_argument("--evidence-dir", type=Path, default=None)
    arguments = parser.parse_args()
    raise SystemExit(main(arguments.profile, arguments.policy, arguments.evidence_dir))
