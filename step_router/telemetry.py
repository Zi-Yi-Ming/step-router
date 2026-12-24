from __future__ import annotations

from typing import Any


def count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _nested(mapping: dict[str, Any], key: str) -> dict[str, Any]:
    value = mapping.get(key)
    return value if isinstance(value, dict) else {}


def extract_usage_metrics(usage: Any) -> dict[str, int | None]:
    if not isinstance(usage, dict):
        return {
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "cached_tokens": None,
            "reasoning_tokens": None,
            "uncached_tokens": None,
        }
    prompt = count(usage.get("prompt_tokens", usage.get("input_tokens")))
    completion = count(usage.get("completion_tokens", usage.get("output_tokens")))
    cached = count(usage.get("cached_tokens"))
    if cached is None:
        cached = count(_nested(usage, "prompt_tokens_details").get("cached_tokens"))
    if cached is None:
        cached = count(_nested(usage, "input_token_details").get("cached_tokens"))
    if prompt is not None and cached is not None and cached > prompt:
        cached = None
    reasoning = count(usage.get("reasoning_tokens"))
    if reasoning is None:
        reasoning = count(_nested(usage, "completion_tokens_details").get("reasoning_tokens"))
    if reasoning is None:
        reasoning = count(_nested(usage, "output_token_details").get("reasoning_tokens"))
    uncached = prompt - cached if prompt is not None and cached is not None else None
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": count(usage.get("total_tokens")),
        "cached_tokens": cached,
        "reasoning_tokens": reasoning,
        "uncached_tokens": uncached,
    }


def flatten_usage_keys(usage: Any, prefix: str = "") -> set[str]:
    if not isinstance(usage, dict):
        return set()
    keys: set[str] = set()
    for name, value in usage.items():
        path = f"{prefix}.{name}" if prefix else str(name)
        keys.add(path)
        if isinstance(value, dict):
            keys.update(flatten_usage_keys(value, path))
    return keys
