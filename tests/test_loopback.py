"""End-to-end local HTTP test. No provider credential is read or forwarded."""

import http.client
import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from step_router import client
from step_router.__main__ import main
from step_router.experiment import ALIAS


class LocalProbe(unittest.TestCase):
    def test_local_sse_error_event_after_partial_content(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"model":"step-5","choices":[{"delta":{"content":"partial"}}]}\n\n')
                self.wfile.write(b'data: {"error":{"message":"server error"}}\n\n')
                self.wfile.write(b'data: [DONE]\n\n')

        with HTTPServer(("127.0.0.1", 0), Handler) as srv:
            thread = threading.Thread(target=srv.serve_forever, args=(.02,), daemon=True)
            thread.start()
            try:
                record = client.request_chat(
                    f"http://127.0.0.1:{srv.server_port}/v1/chat/completions",
                    "step-5", [], "test-key", 5, stream=True,
                )
            finally:
                srv.shutdown()
                thread.join()
        self.assertEqual(record["http_status"], 200)
        self.assertIn("partial", record["content"])
        self.assertIn("server error", record["error"])

    def test_router_sse_over_loopback(self):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, payload["model"], self.headers.get("Authorization")))
                model = next(model for model, alias in ALIAS.items() if alias == payload["model"])
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("x-vsr-selected-model", "step5" if model == "step-5" else "step37-flash")
                self.send_header("x-vsr-selected-decision", "step5-static" if model == "step-5" else "flash-static")
                self.send_header("x-vsr-response-path", "upstream")
                self.end_headers()
                event = dict(model=model, choices=[dict(delta={"content": "OK"}, finish_reason="stop")],
                             usage={"prompt_tokens": 30, "completion_tokens": 2})
                self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\ndata: [DONE]\n\n")

        with HTTPServer(("127.0.0.1", 0), Handler) as srv, tempfile.TemporaryDirectory() as tmp:
            thread = threading.Thread(target=srv.serve_forever, args=(.02,), daemon=True)
            thread.start()
            original_http = http.client.HTTPConnection

            def local(host, port, **kwargs):
                self.assertEqual((host, port), ("127.0.0.1", 8899))
                return original_http(host, srv.server_port, **kwargs)

            try:
                with (patch("step_router.client.http.client.HTTPConnection", side_effect=local),
                      patch("step_router.client.credentials", return_value={"router": ""}),
                      redirect_stdout(io.StringIO())):
                    code = main(["probe", "--live", "--target", "router", "--out", tmp])
            finally:
                srv.shutdown()
                thread.join()
            self.assertEqual(code, 0)
            self.assertEqual(len(requests), 16)
            self.assertTrue(all(p == "/v1/chat/completions" and a is None for p, _, a in requests))
            file, = Path(tmp).glob("*/turns.jsonl")
            self.assertTrue(all(json.loads(r)["cached_tokens"] is None for r in file.read_text().splitlines()))
