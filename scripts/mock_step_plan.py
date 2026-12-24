from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class MockStepPlanHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
            return
        self.send_error(404)

    def do_POST(self):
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
        }
        with self.server.record_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if body.get("stream"):
            chunks = [
                {"model": body.get("model"), "choices": [{"delta": {"reasoning_content": "mock reasoning"}}]},
                {"model": body.get("model"), "choices": [{"delta": {"content": "def merge_sorted_lists(a, b): "}, "finish_reason": None}]},
                {"model": body.get("model"), "choices": [{"delta": {"content": "return sorted(a + b)"}, "finish_reason": "stop"}]},
                {"model": body.get("model"), "choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32}},
            ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in chunks:
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        response = {
            "id": "chatcmpl-step-router-mock",
            "object": "chat.completion",
            "model": body.get("model"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "def merge_sorted_lists(a, b):\n    return sorted(a + b)"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32},
        }
        encoded = json.dumps(response).encode()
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
