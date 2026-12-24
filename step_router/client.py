"""Small streaming client. Only allowlisted telemetry leaves this module."""

import http.client
import json
import os
from getpass import getpass
from pathlib import Path
from time import perf_counter

from .experiment import ALIAS, STEP

DIRECT_PATH = "/step_plan/v1/chat/completions"
ROUTER_PATH = "/v1/chat/completions"


def credentials(targets):
    local = {}
    path = Path(".env")
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.partition("=")
            if name.strip() in ("STEP_PLAN_API_KEY", "STEP_ROUTER_API_KEY"):
                local[name.strip()] = value.strip().strip("\"'")
    result = {}
    for target in targets:
        name = "STEP_PLAN_API_KEY" if target == "direct" else "STEP_ROUTER_API_KEY"
        key = os.environ.get(name, local.get(name, "")).strip()
        if target == "direct" and not key:
            import sys
            if not sys.stdin.isatty():
                raise ValueError("missing STEP_PLAN_API_KEY")
            key = getpass("Step Plan API key (hidden, not saved): ").strip()
            if not key:
                raise ValueError("missing STEP_PLAN_API_KEY")
        if key and (not key.isascii() or not key.isprintable()):
            raise ValueError(f"invalid {name}")
        result[target] = key
    return result


def count(value):
    return value if type(value) is int and value >= 0 else None


def usage_fields(usage):
    prompt = count(usage.get("prompt_tokens"))
    cached = count((usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
    if prompt is None or (cached is not None and cached > prompt):
        cached = None
    return {
        "prompt": prompt, "cached": cached,
        "output": count(usage.get("completion_tokens")),
        "reasoning": count((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")),
    }


def parse_stream(lines, start):
    model = finish = None
    reasoning_ms = content_ms = None
    usage = {}
    done = False
    for raw in lines:
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            done = True
            break
        if not data:
            continue
        chunk = json.loads(data)
        model = chunk.get("model") or model
        if chunk.get("usage"):
            usage.update(chunk["usage"])
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            elapsed = round((perf_counter() - start) * 1000, 2)
            if reasoning_ms is None and (delta.get("reasoning") or delta.get("reasoning_content")):
                reasoning_ms = elapsed
            if content_ms is None and delta.get("content"):
                content_ms = elapsed
            finish = choice.get("finish_reason") or finish
    times = [x for x in (content_ms, reasoning_ms) if x is not None]
    return dict(usage_fields(usage), returned_model=model, finish=finish, done=done,
                first_reasoning_ms=reasoning_ms, first_content_ms=content_ms,
                ttft_ms=content_ms, first_delta_ms=min(times, default=None))


def call(target, model, messages, session, key):
    # http.client does not follow redirects. The Plan key goes only to StepFun.
    if target == "direct":
        conn = http.client.HTTPSConnection("api.stepfun.com", timeout=90)
        path, requested = DIRECT_PATH, model
    elif target == "router":
        conn = http.client.HTTPConnection("127.0.0.1", 8899, timeout=90)
        path, requested = ROUTER_PATH, ALIAS[model]
    else:
        raise ValueError("unsupported endpoint")
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if target == "router":
        headers.update({"x-session-id": session, "x-conversation-id": session})
    if key:
        headers["Authorization"] = f"Bearer {key}"
    body = json.dumps({"model": requested, "stream": True, "max_tokens": 256,
                       "messages": messages}).encode()
    start = perf_counter()
    info = dict(usage_fields({}), ok=False, requested=requested, status=None,
                ttft_ms=None, first_reasoning_ms=None, first_content_ms=None)
    try:
        conn.request("POST", path, body=body, headers=headers)
        response = conn.getresponse()
        info.update(status=response.status, request_id=response.getheader("x-request-id"),
                    selected=response.getheader("x-vsr-selected-model"),
                    decision=response.getheader("x-vsr-selected-decision"),
                    response_path=response.getheader("x-vsr-response-path"),
                    headers_ms=round((perf_counter() - start) * 1000, 2))
        if response.status != 200:
            info["error"] = f"HTTP {response.status}"
            return info
        info.update(parse_stream(response, start))
        accepted = {model}
        if target == "router":
            accepted.add("step5" if model == STEP else "step37-flash")
        identity = info["selected"] if target == "router" else None
        reported = info["returned_model"]
        if identity and identity not in accepted:
            info["error"] = "unexpected selected model"
        elif reported not in accepted and not (identity and reported in {None, requested}):
            info["error"] = "unverified response model"
        elif info["response_path"] not in (None, "upstream"):
            info["error"] = "non-upstream response"
        elif not info["done"] or not info["finish"]:
            info["error"] = "incomplete stream"
        elif info["first_content_ms"] is None:
            info["error"] = "no answer content"
        else:
            info["ok"] = True
    except (OSError, http.client.HTTPException, ValueError, AttributeError, TypeError) as exc:
        info["error"] = type(exc).__name__
    finally:
        conn.close()
        info["elapsed_ms"] = round((perf_counter() - start) * 1000, 2)
    return info
