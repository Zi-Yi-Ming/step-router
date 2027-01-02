from __future__ import annotations

import argparse
import hashlib
import json
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_MODELS = (
    "step-router", "step-5-explicit", "step-3.7-flash-explicit",
    "step-router-v2", "vllm-sr/auto", "stepthesis/step5", "stepthesis/step37-flash",
)
MAX_REQUEST_BODY_BYTES = 16 * 1024 * 1024
MAX_REJECTED_BODY_BYTES = 4 * 1024 * 1024
REJECTED_DRAIN_TIMEOUT = 1.0
_LIMITER_INIT_LOCK = threading.Lock()
MOCK_MESSAGES_TOOL_INPUTS = {
    "read_file": {"path": "mock/note.txt"},
    "lookup": {"term": "mock"},
    "read": {"path": "note.txt"},
}


class RequestLimiter:
    def __init__(self, max_requests: int | None = None) -> None:
        if max_requests is not None and max_requests < 0:
            raise ValueError("max_requests must be non-negative")
        self.max_requests = max_requests
        self.accepted_requests = 0
        self.rejected_requests = 0
        self.lock = threading.Lock()

    def try_accept(self) -> bool:
        with self.lock:
            if self.max_requests is not None and self.accepted_requests >= self.max_requests:
                self.rejected_requests += 1
                return False
            self.accepted_requests += 1
            return True

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "enforcement": "hard" if self.max_requests is not None else "disabled",
                "hard_limit": self.max_requests,
                "accepted_requests": self.accepted_requests,
                "rejected_requests": self.rejected_requests,
            }


def authorization_fingerprint(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest() if value else ""


def mock_usage() -> dict[str, Any]:
    return {
        "prompt_tokens": 20,
        "completion_tokens": 8,
        "total_tokens": 28,
        "prompt_tokens_details": {"cached_tokens": 12},
        "completion_tokens_details": {"reasoning_tokens": 3},
    }


def _messages(body: dict[str, Any]) -> list[dict[str, Any]]:
    return [message for message in body.get("messages", []) if isinstance(message, dict)]


def _content_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    content = message.get("content")
    return [block for block in content if isinstance(block, dict)] if isinstance(content, list) else []


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    return " ".join(
        str(block.get("text", "")) for block in _content_blocks(message) if block.get("type") == "text"
    )


def _has_tool_result(body: dict[str, Any]) -> bool:
    return any(
        message.get("role") == "tool"
        or any(block.get("type") == "tool_result" for block in _content_blocks(message))
        for message in _messages(body)
    )


def _tool_choice_disabled(body: dict[str, Any]) -> bool:
    choice = body.get("tool_choice")
    return choice == "none" or (isinstance(choice, dict) and choice.get("type") == "none")


def _wants_tool_call(body: dict[str, Any], *, messages_api: bool = False) -> bool:
    if _has_tool_result(body) or not body.get("tools") or _tool_choice_disabled(body):
        return False
    if messages_api and _wants_read_tool_call(body):
        return True
    if messages_api and any("[MOCK_TEXT]" in _message_text(message) for message in _messages(body)):
        return False
    if body.get("tool_choice") is not None:
        return True
    if messages_api:
        # Real Step Code Messages sessions send tools without a tool_choice.
        # Only opt into a synthetic tool call when the prompt asks for one.
        return any("[MOCK_TOOL]" in _message_text(message) for message in _messages(body))
    return True


def _wants_read_tool_call(body: dict[str, Any]) -> bool:
    return (
        not _has_tool_result(body)
        and bool(body.get("tools"))
        and not _tool_choice_disabled(body)
        and any("[MOCK_READ_OK]" in _message_text(message) for message in _messages(body))
    )


def _tool_name(body: dict[str, Any]) -> str:
    tools = body.get("tools") or []
    if tools and isinstance(tools[0], dict):
        if tools[0].get("name"):
            return str(tools[0]["name"])
        function = tools[0].get("function") or {}
        if isinstance(function, dict) and function.get("name"):
            return str(function["name"])
    return "mock_tool"


def _tool_call_input(name: str) -> dict[str, Any]:
    return dict(MOCK_MESSAGES_TOOL_INPUTS.get(name, {}))


def _tool_call_arguments(body: dict[str, Any]) -> str:
    return json.dumps(_tool_call_input(_tool_name(body)), ensure_ascii=False, separators=(",", ":"))


def _wants_stream_error(body: dict[str, Any]) -> bool:
    return any("[MOCK_ERROR]" in _message_text(message) for message in _messages(body))


def _includes_usage(body: dict[str, Any]) -> bool:
    stream_options = body.get("stream_options")
    return isinstance(stream_options, dict) and stream_options.get("include_usage") is True


def simulated_response_model(body: dict[str, Any]) -> str | None:
    """Return the upstream model a real Router would report for this request model."""
    model = body.get("model")
    if model == "step-router":
        text = " ".join(_message_text(message) for message in _messages(body))
        return "mock-flash" if "[MOCK_ROUTE_FLASH]" in text else "mock-step-5"
    if model == "step-5-explicit":
        return "mock-step-5"
    if model == "step-3.7-flash-explicit":
        return "mock-flash"
    return None


def build_mock_response(body: dict[str, Any], response_model: str | None = None) -> dict[str, Any]:
    model = response_model or body.get("model") or "mock-model"
    if _wants_tool_call(body):
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "call_mock_1",
                "type": "function",
                "function": {"name": _tool_name(body), "arguments": _tool_call_arguments(body)},
            }],
        }
        finish_reason = "tool_calls"
    else:
        content = "mock tool result received" if _has_tool_result(body) else "def merge_sorted_lists(a, b):\n    return sorted(a + b)"
        message = {"role": "assistant", "content": content}
        finish_reason = "stop"
    return {
        "id": "chatcmpl-step-router-mock",
        "object": "chat.completion",
        "created": int(datetime.now(timezone.utc).timestamp()),
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": mock_usage(),
    }


def build_mock_stream_chunks(body: dict[str, Any], response_model: str | None = None) -> list[dict[str, Any]]:
    model = response_model or body.get("model") or "mock-model"
    created = int(datetime.now(timezone.utc).timestamp())

    def chunk(choices: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
        return {
            "id": "chatcmpl-step-router-mock",
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": choices,
            **extra,
        }

    if _wants_stream_error(body):
        return [
            chunk([{"index": 0, "delta": {"content": "partial"}, "finish_reason": None}]),
            chunk([], error={"type": "server_error", "message": "mock stream error"}),
        ]
    if _wants_tool_call(body):
        chunks = [
            chunk([{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]),
            chunk([{"index": 0, "delta": {"tool_calls": [{
                "index": 0,
                "id": "call_mock_1",
                "type": "function",
                "function": {"name": _tool_name(body), "arguments": _tool_call_arguments(body)},
            }]}, "finish_reason": None}]),
            chunk([{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]),
        ]
        if _includes_usage(body):
            chunks.append(chunk([], usage=mock_usage()))
        return chunks
    content = "mock tool result received" if _has_tool_result(body) else "def merge_sorted_lists(a, b):\n    return sorted(a + b)"
    chunks = [
        chunk([{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]),
        chunk([{"index": 0, "delta": {"reasoning": "mock reasoning", "reasoning_content": "mock reasoning"}, "finish_reason": None}]),
        chunk([{"index": 0, "delta": {"content": content}, "finish_reason": None}]),
        chunk([{"index": 0, "delta": {}, "finish_reason": "stop"}]),
    ]
    if _includes_usage(body):
        chunks.append(chunk([], usage=mock_usage()))
    return chunks


def build_messages_response(body: dict[str, Any], response_model: str | None = None) -> dict[str, Any]:
    if _wants_tool_call(body, messages_api=True):
        read_call = _wants_read_tool_call(body)
        tool_name = "read" if read_call else _tool_name(body)
        content = [{
            "type": "tool_use", "id": "call_mock_1",
            "name": tool_name,
            "input": _tool_call_input(tool_name),
        }]
        stop_reason = "tool_use"
    else:
        text = "mock tool result received" if _has_tool_result(body) else "def merge_sorted_lists(a, b):\n    return sorted(a + b)"
        content = [{"type": "text", "text": text}]
        stop_reason = "end_turn"
    return {
        "id": "msg-step-router-mock",
        "type": "message",
        "role": "assistant",
        "model": response_model or body.get("model") or "mock-model",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 20, "output_tokens": 8},
    }


def build_messages_stream_chunks(body: dict[str, Any], response_model: str | None = None) -> list[dict[str, Any]]:
    response = build_messages_response(body, response_model)
    events = [{
        "type": "message_start",
        "message": {**response, "content": [], "stop_reason": None, "usage": {"input_tokens": 20, "output_tokens": 0}},
    }]
    for index, block in enumerate(response["content"]):
        start_block = {**block}
        if block["type"] == "text":
            start_block["text"] = ""
        elif block["type"] == "tool_use":
            start_block["input"] = {}
        events.append({"type": "content_block_start", "index": index, "content_block": start_block})
        if block["type"] == "text":
            delta = {"type": "text_delta", "text": block["text"]}
        else:
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        events.append({"type": "content_block_delta", "index": index, "delta": delta})
        events.append({"type": "content_block_stop", "index": index})
    events.append({
        "type": "message_delta",
        "delta": {"stop_reason": response["stop_reason"], "stop_sequence": None},
        "usage": {"output_tokens": 8},
    })
    events.append({"type": "message_stop"})
    return events


class MockStepPlanHandler(BaseHTTPRequestHandler):
    timeout = 10

    def _request_limiter(self) -> RequestLimiter:
        limiter = getattr(self.server, "request_limiter", None)
        if limiter is None:
            with _LIMITER_INIT_LOCK:
                limiter = getattr(self.server, "request_limiter", None)
                if limiter is None:
                    limiter = RequestLimiter(getattr(self.server, "max_requests", None))
                    self.server.request_limiter = limiter
        return limiter

    def _content_length(self) -> int | None:
        raw = self.headers.get("Content-Length")
        if raw is None:
            return 0
        try:
            length = int(raw)
        except (TypeError, ValueError):
            return None
        if length < 0:
            return None
        return length

    def _drain_rejected_body(self) -> bool:
        """Consume a bounded request body before closing a rejected connection.

        Closing a socket with unread request bytes can reset the connection on
        Windows, which aborts the client before it reads the 429 response.
        """
        length = self._content_length()
        if length is None or length > MAX_REJECTED_BODY_BYTES:
            self.close_connection = True
            return False
        if length == 0:
            return True
        try:
            previous_timeout = self.connection.gettimeout()
        except OSError:
            previous_timeout = None
        remaining = length
        try:
            self.connection.settimeout(REJECTED_DRAIN_TIMEOUT)
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 65536))
                if not chunk:
                    self.close_connection = True
                    return False
                remaining -= len(chunk)
            return True
        except (TimeoutError, OSError):
            self.close_connection = True
            return False
        finally:
            try:
                self.connection.settimeout(previous_timeout)
            except OSError:
                pass

    def _send_json_error(self, status: int, error_type: str, message: str, *, close: bool = False) -> None:
        payload = json.dumps({"error": {"type": error_type, "message": message}}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        if close:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/stats":
            payload = json.dumps(self._request_limiter().snapshot()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
            return
        if self.path == "/v1/models":
            payload = json.dumps({
                "object": "list",
                "data": [{"id": name, "object": "model"} for name in PUBLIC_MODELS],
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_error(404)

    def do_POST(self):
        if self.path not in {"/step_plan/v1/chat/completions", "/step_plan/v1/messages", "/v1/messages"}:
            self.send_error(404)
            return
        if not self._request_limiter().try_accept():
            self._drain_rejected_body()
            self._send_json_error(
                429, "rate_limit_error", "mock POST request limit exceeded", close=True,
            )
            return
        length = self._content_length()
        if length is None or length > MAX_REQUEST_BODY_BYTES:
            self.close_connection = True
            self._send_json_error(
                400, "invalid_request_error", "invalid or oversized Content-Length", close=True,
            )
            return
        try:
            raw_body = self.rfile.read(length) if length else b""
        except (TimeoutError, OSError):
            self.close_connection = True
            return
        try:
            body = json.loads(raw_body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.send_error(400)
            return
        if not isinstance(body, dict):
            self.send_error(400)
            return
        simulate = getattr(self.server, "simulate_router_upstream", False)
        response_model = simulated_response_model(body) if simulate else None
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "path": self.path,
            "model": body.get("model"),
            "response_model": response_model or body.get("model"),
            "authorization_present": bool(self.headers.get("Authorization")),
            "authorization_sha256": authorization_fingerprint(self.headers.get("Authorization", "")),
            "x_api_key_present": bool(self.headers.get("x-api-key")),
            "x_api_key_sha256": authorization_fingerprint(self.headers.get("x-api-key", "")),
            "session_affinity": self.headers.get("x-session-affinity"),
            "reasoning_effort": body.get("reasoning_effort"),
            "tools": body.get("tools"),
            "tool_choice": body.get("tool_choice"),
            "messages": body.get("messages"),
            "body": body,
        }
        with self.server.record_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunks = (
                build_messages_stream_chunks(body, response_model)
                if self.path.endswith("/messages")
                else build_mock_stream_chunks(body, response_model)
            )
            for chunk in chunks:
                if self.path.endswith("/messages"):
                    self.wfile.write(("event: " + chunk["type"] + "\ndata: " + json.dumps(chunk, ensure_ascii=False) + "\n\n").encode())
                else:
                    self.wfile.write(("data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n").encode())
                self.wfile.flush()
            if not self.path.endswith("/messages"):
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            return
        if _wants_stream_error(body):
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": {"message": "mock request error"}}).encode())
            return
        response = (
            build_messages_response(body, response_model)
            if self.path.endswith("/messages")
            else build_mock_response(body, response_model)
        )
        encoded = json.dumps(response, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, *_args):
        pass


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--record", type=Path, default=ROOT / "results" / "mock-requests.jsonl")
    parser.add_argument("--port-file", type=Path, default=None)
    parser.add_argument("--simulate-router-upstream", action="store_true")
    parser.add_argument("--max-requests", type=int, default=None,
                        help="hard limit for accepted POST requests (default: unlimited)")
    args = parser.parse_args()
    if args.max_requests is not None and args.max_requests < 0:
        parser.error("--max-requests must be non-negative")
    args.record.parent.mkdir(parents=True, exist_ok=True)
    args.record.write_text("", encoding="utf-8")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), MockStepPlanHandler)
    server.record_path = args.record
    server.simulate_router_upstream = args.simulate_router_upstream
    server.max_requests = args.max_requests
    server.request_limiter = RequestLimiter(args.max_requests)
    actual_port = server.server_address[1]
    if args.port_file is not None:
        args.port_file.parent.mkdir(parents=True, exist_ok=True)
        args.port_file.write_text(str(actual_port), encoding="utf-8")
    print(f"mock_step_plan listening on 127.0.0.1:{actual_port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
