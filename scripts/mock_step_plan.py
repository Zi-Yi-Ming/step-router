from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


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


def _wants_tool_call(body: dict[str, Any]) -> bool:
    return bool(body.get("tools")) and body.get("tool_choice") != "none" and not _has_tool_result(body)


def _tool_name(body: dict[str, Any]) -> str:
    tools = body.get("tools") or []
    if tools and isinstance(tools[0], dict):
        if tools[0].get("name"):
            return str(tools[0]["name"])
        function = tools[0].get("function") or {}
        if isinstance(function, dict) and function.get("name"):
            return str(function["name"])
    return "mock_tool"


def _wants_stream_error(body: dict[str, Any]) -> bool:
    return any("[MOCK_ERROR]" in _message_text(message) for message in _messages(body))


def _includes_usage(body: dict[str, Any]) -> bool:
    stream_options = body.get("stream_options")
    return isinstance(stream_options, dict) and stream_options.get("include_usage") is True


def build_mock_response(body: dict[str, Any]) -> dict[str, Any]:
    model = body.get("model") or "mock-model"
    if _wants_tool_call(body):
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "call_mock_1",
                "type": "function",
                "function": {"name": _tool_name(body), "arguments": '{"term":"mock"}'},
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


def build_mock_stream_chunks(body: dict[str, Any]) -> list[dict[str, Any]]:
    model = body.get("model") or "mock-model"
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
                "function": {"name": _tool_name(body), "arguments": '{"term":"mock"}'},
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


def build_messages_response(body: dict[str, Any]) -> dict[str, Any]:
    if _wants_tool_call(body):
        content = [{
            "type": "tool_use", "id": "call_mock_1",
            "name": _tool_name(body), "input": {"term": "mock"},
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
        "model": body.get("model") or "mock-model",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 20, "output_tokens": 8},
    }


def build_messages_stream_chunks(body: dict[str, Any]) -> list[dict[str, Any]]:
    response = build_messages_response(body)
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
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
            return
        self.send_error(404)

    def do_POST(self):
        if self.path not in {"/step_plan/v1/chat/completions", "/step_plan/v1/messages"}:
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            body = json.loads(self.rfile.read(length))
        except json.JSONDecodeError:
            self.send_error(400)
            return
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "path": self.path,
            "model": body.get("model"),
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
            chunks = build_messages_stream_chunks(body) if self.path.endswith("/messages") else build_mock_stream_chunks(body)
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
        response = build_messages_response(body) if self.path.endswith("/messages") else build_mock_response(body)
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
    args = parser.parse_args()
    args.record.parent.mkdir(parents=True, exist_ok=True)
    args.record.write_text("", encoding="utf-8")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), MockStepPlanHandler)
    server.record_path = args.record
    print(f"mock_step_plan listening on 127.0.0.1:{args.port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
