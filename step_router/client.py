"""Single HTTP/SSE client for direct Step Plan and local Router calls."""

from __future__ import annotations

import http.client
import json
import os
from getpass import getpass
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping
from urllib.parse import urlsplit

from .env import load_project_env
from .identity import validate_identity
from .settings import DIRECT_PATH, MODEL_SPECS, ROUTER_PATH, native_model_id
from .telemetry import count, extract_usage_metrics


def credentials(targets, root: Path | None = None):
    local = load_project_env(root or Path.cwd())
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


def usage_fields(usage):
    metrics = extract_usage_metrics(usage)
    return {
        "prompt": metrics["prompt_tokens"],
        "cached": metrics["cached_tokens"],
        "output": metrics["completion_tokens"],
        "reasoning": metrics["reasoning_tokens"],
    }


def parse_stream(lines, start, collect_timing=False):
    model = finish = None
    reasoning_ms = content_ms = None
    usage = {}
    content_parts = []
    done = False
    error = None
    first_data_at = None
    last_data_at = None
    for raw in lines:
        if not raw.startswith(b"data:"):
            continue
        if collect_timing:
            now = perf_counter()
            if first_data_at is None:
                first_data_at = now
            last_data_at = now
        data = raw[5:].strip()
        if data == b"[DONE]":
            done = True
            break
        if not data:
            continue
        chunk = json.loads(data)
        if isinstance(chunk, dict) and chunk.get("error"):
            detail = chunk["error"]
            message = detail.get("message") if isinstance(detail, dict) else str(detail)
            error = "stream error: " + str(message or "unknown error")[:500]
        model = chunk.get("model") or model
        if chunk.get("usage"):
            usage.update(chunk["usage"])
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            elapsed = round((perf_counter() - start) * 1000, 2)
            reasoning = delta.get("reasoning") or delta.get("reasoning_content")
            content = delta.get("content")
            if reasoning_ms is None and reasoning:
                reasoning_ms = elapsed
            if content_ms is None and content:
                content_ms = elapsed
            if isinstance(content, str):
                content_parts.append(content)
            finish = choice.get("finish_reason") or finish
    times = [value for value in (content_ms, reasoning_ms) if value is not None]
    return {
        **usage_fields(usage),
        "raw_usage": usage,
        "returned_model": model,
        "finish": finish,
        "done": done,
        "error": error,
        "content": "".join(content_parts),
        "first_reasoning_ms": reasoning_ms,
        "first_content_ms": content_ms,
        "ttft_ms": content_ms,
        "first_delta_ms": min(times, default=None),
        "sse_first_data_ms": round((first_data_at - start) * 1000, 3) if collect_timing and first_data_at else None,
        "sse_last_data_ms": round((last_data_at - start) * 1000, 3) if collect_timing and last_data_at else None,
        "sse_data_span_ms": round((last_data_at - first_data_at) * 1000, 3) if collect_timing and first_data_at and last_data_at else None,
    }


def _connection(url: str, timeout: float):
    parsed = urlsplit(url)
    if parsed.scheme == "https":
        return http.client.HTTPSConnection(parsed.hostname, parsed.port or 443, timeout=timeout)
    if parsed.scheme == "http":
        return http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=timeout)
    raise ValueError("unsupported URL scheme")


def _request_path(url: str) -> str:
    parsed = urlsplit(url)
    return parsed.path + (("?" + parsed.query) if parsed.query else "")


def request_chat(
    url: str,
    model: str,
    messages: list[dict[str, str]],
    api_key: str,
    timeout: float,
    extra_headers: Mapping[str, str] | None = None,
    max_tokens: int = 128,
    temperature: float = 0,
    stream: bool = False,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    if stream:
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if stream else "application/json",
        **(extra_headers or {}),
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    conn = _connection(url, timeout)
    started = perf_counter()
    status = None
    response_headers: Any = {}
    headers_at: float | None = None
    response = None
    body: Any = {}
    content = ""
    usage = None
    response_model = None
    first_reasoning_ms = None
    ttft_ms = None
    finish = None
    done = False
    error = None
    parsed: dict[str, Any] = {}
    try:
        conn.request("POST", _request_path(url), body=json.dumps(payload).encode(), headers=headers)
        response = conn.getresponse()
        headers_at = perf_counter()
        status = response.status
        response_headers = response.headers
        if status != 200:
            error = f"HTTP {status}"
        elif stream:
            parsed = parse_stream(response, started, collect_timing=True)
            content = parsed["content"]
            usage = parsed["raw_usage"]
            response_model = parsed["returned_model"]
            first_reasoning_ms = parsed["first_reasoning_ms"]
            ttft_ms = parsed["ttft_ms"]
            finish = parsed["finish"]
            done = parsed["done"]
            if parsed.get("error"):
                error = parsed["error"]
            elif not done:
                error = "incomplete stream"
        else:
            raw = response.read().decode("utf-8", errors="replace")
            try:
                body = json.loads(raw)
            except json.JSONDecodeError:
                body = {"raw": raw}
            content = _response_content(body)
            response_model = body.get("model") if isinstance(body, dict) else None
            usage = body.get("usage") if isinstance(body, dict) else None
            done = True
            try:
                finish = body["choices"][0].get("finish_reason")
            except (KeyError, IndexError, TypeError):
                finish = None
    except (OSError, http.client.HTTPException, ValueError, AttributeError, TypeError) as exc:
        error = type(exc).__name__
    finally:
        conn.close()
        finished = perf_counter()
        headers_ms = round((headers_at - started) * 1000, 2) if headers_at is not None else None
    metrics = extract_usage_metrics(usage)
    return {
        "http_status": status,
        "request_model": model,
        "request_url_path": urlsplit(url).path,
        "response_model": response_model,
        "observed_backend_model": response_model,
        "request_id": (response.getheader("x-request-id") if response is not None else None) or (body.get("id") if isinstance(body, dict) else None),
        "router_selected_model": response.getheader("x-vsr-selected-model") if response is not None else None,
        "router_selected_decision": response.getheader("x-vsr-selected-decision") if response is not None else None,
        "router_response_path": response.getheader("x-vsr-response-path") if response is not None else None,
        "router_trace": response.getheader("x-vsr-trace") if response is not None else None,
        "stream": stream,
        "first_reasoning_ms": first_reasoning_ms,
        "first_content_ms": ttft_ms,
        "ttft_ms": ttft_ms,
        "first_delta_ms": parsed.get("first_delta_ms") if stream else None,
        "sse_first_data_ms": parsed.get("sse_first_data_ms") if stream else None,
        "sse_last_data_ms": parsed.get("sse_last_data_ms") if stream else None,
        "sse_data_span_ms": parsed.get("sse_data_span_ms") if stream else None,
        "ttft_status": "observed" if ttft_ms is not None else "not_observed" if stream else "not_available_non_streaming",
        "time_to_headers_ms": headers_ms,
        "latency_ms": round((finished - started) * 1000, 2),
        "total_latency_ms": round((finished - started) * 1000, 2),
        "usage": usage,
        "usage_metrics": metrics,
        "prompt_tokens": metrics["prompt_tokens"],
        "cached_tokens": metrics["cached_tokens"],
        "uncached_tokens": metrics["uncached_tokens"],
        "completion_tokens": metrics["completion_tokens"],
        "reasoning_tokens": metrics["reasoning_tokens"],
        "content": content,
        "finish": finish,
        "done": done,
        "error": error.replace(api_key, "***REDACTED***") if error and api_key else error,
    }


def _response_content(body: Any) -> str:
    try:
        content = body["choices"][0]["message"]["content"]
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    except (KeyError, IndexError, TypeError):
        pass
    return ""


def _logical_model(model: str) -> str | None:
    if model in MODEL_SPECS:
        return model
    for key, spec in MODEL_SPECS.items():
        if model in {spec["model_id"], spec["router_model"], spec["selected_model"]}:
            return key
    return None


def call(target, model, messages, session, key, env=None):
    env = env or {}
    logical = _logical_model(model)
    if target == "direct":
        url, requested = "https://api.stepfun.com" + DIRECT_PATH, model
        native_model = model
        router_model = model
    elif target == "router":
        native_model = native_model_id(env, logical) if logical else model
        router_model = MODEL_SPECS[logical]["router_model"] if logical else model
        url, requested = "http://127.0.0.1:8899" + ROUTER_PATH, router_model
    else:
        raise ValueError("unsupported endpoint")
    extra = {"x-session-id": session, "x-conversation-id": session} if target == "router" else None
    data = request_chat(url, requested, messages, key, 90, extra_headers=extra, max_tokens=256, stream=True)
    info = {
        "prompt": data["prompt_tokens"],
        "cached": data["cached_tokens"],
        "output": data["completion_tokens"],
        "reasoning": data["reasoning_tokens"],
        "ok": False,
        "requested": requested,
        "status": data["http_status"],
        "request_id": data["request_id"],
        "selected": data["router_selected_model"],
        "decision": data["router_selected_decision"],
        "response_path": data["router_response_path"],
        "headers_ms": data["time_to_headers_ms"],
        "ttft_ms": data["ttft_ms"],
        "first_reasoning_ms": data["first_reasoning_ms"],
        "first_content_ms": data["first_content_ms"],
        "first_delta_ms": data["first_delta_ms"],
        "returned_model": data["response_model"],
        "finish": data["finish"],
        "done": data["done"],
        "elapsed_ms": data["total_latency_ms"],
        "error": data["error"],
        "identity_status": None,
        "identity_errors": [],
    }
    if data["error"]:
        return info
    identity = validate_identity(
        target=target,
        logical_model=logical or model,
        requested_model=requested,
        native_model=native_model,
        router_model=router_model,
        selected_model=info["selected"],
        selected_decision=info["decision"],
        response_model=info["returned_model"],
        response_path=info["response_path"],
        expected_selected_model=MODEL_SPECS[logical]["selected_model"] if logical and target == "router" else None,
        expected_decision=MODEL_SPECS[logical]["decision"] if logical and target == "router" else None,
    )
    info["identity_status"] = identity["status"]
    info["identity_errors"] = identity["errors"]
    if identity["status"] != "verified":
        info["error"] = "; ".join(identity["errors"])
    elif not info["done"] or not info["finish"]:
        info["error"] = "incomplete stream"
    elif info["first_content_ms"] is None:
        info["error"] = "no answer content"
    else:
        info["ok"] = True
    return info
