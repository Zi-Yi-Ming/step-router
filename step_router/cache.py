from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from .client import request_chat
from .env import load_project_env
from .experiment import FLASH, LABELS, STEP, TRACE, choose
from .identity import validate_identity
from .lookahead import LookaheadConfig, LookaheadState
from .report import write_report as write_html_report
from .settings import router_base_url, MODEL_SPECS, chat_url, native_model_id, resolve_api_key, step_plan_base_url
from .telemetry import extract_usage_metrics

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "A": ["step5", "step5", "step5", "step5"],
    "B": ["step37-flash", "step37-flash", "step37-flash", "step37-flash"],
    "C": ["step5", "step5", "step37-flash", "step5"],
    "D": ["step5", "step37-flash", "step5", "step37-flash"],
}
SYSTEM_PROMPT = "You are a long-context coding agent. Use the supplied public context and answer concisely."
TASKS = [
    "Identify the main module and describe its responsibility in one sentence.",
    "Give one concise bug hypothesis based on the simulated tool output.",
    "Propose the smallest plausible fix in one sentence.",
    "State the next debugging step in one sentence.",
]
EXTRACTION_TASKS = [
    "Extract the main module name and return only the name.",
    "Extract the failing test name and return only the name.",
    "Extract the proposed fix as a short phrase.",
    "Extract the next debugging step as a short phrase.",
]
FIXED_ASSISTANT = [
    "ACK: initial inspection complete.",
    "ACK: root-cause hypothesis recorded.",
    "ACK: patch proposal recorded.",
]
TOOL_BLOCKS = [
    "# simulated repository file: router/prefix_cache.py\n"
    "def prefix_key(model, messages):\n"
    "    return model, tuple((m['role'], m['content']) for m in messages)\n",
    "# simulated test log\n"
    "test_prefix_reuse_after_append PASSED\n"
    "test_model_switch_isolation PASSED\n"
    "test_tool_output_append_only PASSED\n",
    "# simulated tool output\n"
    "cache_namespace=provider-managed\n"
    "history_mode=append-only\n"
    "tool_schema=static\n",
]
FIXED_SNIPPETS = [
    "def parse_config(raw):\n    return {line.split('=', 1)[0]: line.split('=', 1)[1] for line in raw.splitlines() if '=' in line}\n",
    "class RouterContext:\n    def __init__(self, request_id, messages):\n        self.request_id = request_id\n        self.messages = messages\n",
    "Tool output: tests/test_router.py::test_prefix_cache FAILED expected=128 actual=0\n",
    "Design note: prefix identity includes model id, tool schema, message order, and serialized system prompt.\n",
    "def select_model(features):\n    if features['complexity'] > 0.7:\n        return 'step-5'\n    return 'step-3.7-flash'\n",
    "Operational note: cache statistics are provider-specific and must be treated as missing unless explicitly returned.\n",
]


def normalize_groups(groups: str | None, policies: bool) -> list[str]:
    if groups is None:
        return list("ABCDEF") if policies else list("ABCD")
    parts = groups.split(",")
    if any(not part.strip() for part in parts):
        raise ValueError("groups must be a comma-separated subset of A-G")
    selected = [part.strip().upper() for part in parts]
    if any(group not in {"A", "B", "C", "D", "E", "F", "G"} for group in selected):
        raise ValueError("groups must be a comma-separated subset of A-G")
    return list(dict.fromkeys(selected))


def build_tool_output(target_tokens: int = 1024) -> str:
    target_chars = max(1, target_tokens) * 4
    parts = ["SIMULATED_TOOL_OUTPUT_BEGIN\n"]
    length = len(parts[0])
    index = 0
    while length < target_chars:
        block = f"\n# deterministic block {index:04d}\n" + TOOL_BLOCKS[index % len(TOOL_BLOCKS)]
        parts.append(block)
        length += len(block)
        index += 1
    parts.append("\nSIMULATED_TOOL_OUTPUT_END\n")
    return "".join(parts)


def build_plan(
    context_tokens: int,
    repeats: int,
    run_id: str,
    policies: bool = False,
    groups: str | None = None,
    task_mode: str = "reasoning",
    tool_output_turns: list[int] | None = None,
    tool_output_tokens: int = 1024,
) -> list[dict[str, Any]]:
    if task_mode not in {"reasoning", "information-extraction"}:
        raise ValueError("task_mode must be reasoning or information-extraction")
    selected_groups = normalize_groups(groups, policies)
    tool_output_turns = sorted(set(tool_output_turns or []))
    if any(turn < 1 or turn > 4 for turn in tool_output_turns):
        raise ValueError("tool output turns must be between 1 and 4")
    plan: list[dict[str, Any]] = []
    for repeat in range(repeats):
        for group in selected_groups:
            sequence = GROUPS.get(group)
            prefix_id = hashlib.sha256(f"{run_id}:{group}:{repeat}".encode()).hexdigest()[:16]
            for turn in range(1, 5):
                model = sequence[turn - 1] if sequence else (STEP if TRACE[turn - 1][0] >= 0.7 else FLASH) if group == "E" else "dynamic"
                plan.append({
                    "run_id": run_id,
                    "group": group,
                    "repeat": repeat,
                    "turn": turn,
                    "model": model,
                    "prefix_id": prefix_id,
                    "context_tokens_target": context_tokens,
                    "task_mode": task_mode,
                    "tool_output_turns": tool_output_turns,
                    "tool_output_tokens": tool_output_tokens,
                })
    return plan


def build_public_context(target_tokens: int, prefix_id: str) -> str:
    target_chars = max(1, target_tokens) * 4
    parts = [f"PUBLIC_CONTEXT_ID={prefix_id}\n"]
    length = len(parts[0])
    index = 0
    while length < target_chars:
        block = f"\n--- FIXED BLOCK {index:04d} ---\n{FIXED_SNIPPETS[index % len(FIXED_SNIPPETS)]}\n"
        parts.append(block)
        length += len(block)
        index += 1
    return "".join(parts)


def _plan_model_keys(plan: list[dict[str, Any]]) -> set[str]:
    keys: set[str] = set()
    for item in plan:
        model = item["model"]
        if model in {"step5", STEP}:
            keys.add("step5")
        elif model in {"step37-flash", FLASH}:
            keys.add("step37-flash")
        elif model == "dynamic":
            keys.update(MODEL_SPECS)
        else:
            raise ValueError(f"unknown planned model: {model}")
    return keys


def _validate_reasoning_effort(reasoning_effort: str | None, model_keys: set[str]) -> None:
    if reasoning_effort is None:
        return
    if not isinstance(reasoning_effort, str):
        raise ValueError("reasoning_effort must be a string")
    allowed = set.intersection(*(set(MODEL_SPECS[key]["reasoning_efforts"]) for key in model_keys))
    if reasoning_effort not in allowed:
        raise ValueError(
            f"reasoning_effort must be one of {', '.join(sorted(allowed))} for the selected models"
        )


def _estimate_messages_tokens(messages: list[dict[str, str]]) -> int:
    return sum(max(1, (len(message.get("content", "")) + 3) // 4) + 4 for message in messages)


def _estimate_input_tokens(
    messages: list[dict[str, str]],
    previous_prompt_tokens: int | None,
    previous_message_count: int,
) -> tuple[int, int, str]:
    appended = _estimate_messages_tokens(messages[previous_message_count:])
    if previous_prompt_tokens is None:
        estimated = _estimate_messages_tokens(messages)
        return estimated, appended, "message_chars_div_4"
    return previous_prompt_tokens + appended, appended, "previous_prompt_plus_appended_messages"


def _mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 3) if values else None


def _percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = round((len(ordered) - 1) * quantile)
    return round(ordered[index], 3)


def _record_metrics(record: dict[str, Any]) -> dict[str, Any]:
    extracted = extract_usage_metrics(record.get("usage"))
    supplied = record.get("usage_metrics")
    metrics = {**extracted, **supplied} if isinstance(supplied, dict) else extracted
    if metrics.get("uncached_tokens") is None and type(metrics.get("prompt_tokens")) is int and type(metrics.get("cached_tokens")) is int:
        metrics["uncached_tokens"] = metrics["prompt_tokens"] - metrics["cached_tokens"]
    return metrics


def _cache_observable(record: dict[str, Any]) -> bool:
    metrics = _record_metrics(record)
    return type(metrics.get("prompt_tokens")) is int and type(metrics.get("cached_tokens")) is int


def _model_cache_stats(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for model_key in dict.fromkeys(record.get("model_key") for record in records if record.get("model_key")):
        rows = [record for record in records if record.get("model_key") == model_key and _cache_observable(record)]
        hits = [record for record in rows if _record_metrics(record)["cached_tokens"] > 0]
        prompt_sum = sum(_record_metrics(record)["prompt_tokens"] for record in rows) if rows else None
        cached_sum = sum(_record_metrics(record)["cached_tokens"] for record in rows) if rows else None
        hit_prompt_sum = sum(_record_metrics(record)["prompt_tokens"] for record in hits) if hits else None
        hit_cached_sum = sum(_record_metrics(record)["cached_tokens"] for record in hits) if hits else None
        stats[model_key] = {
            "cache_observable_calls": len(rows),
            "nonzero_hit_probability": len(hits) / len(rows) if rows else None,
            "conditional_cached_tokens_sum": hit_cached_sum,
            "conditional_cached_tokens_mean": round(hit_cached_sum / len(hits), 3) if hits else None,
            "conditional_hit_rate": hit_cached_sum / hit_prompt_sum if hits and hit_prompt_sum else None,
            "unconditional_weighted_hit_rate": cached_sum / prompt_sum if rows and prompt_sum else None,
        }
    return stats


def summarize_records(records: list[dict[str, Any]], planned: int | None = None) -> dict[str, Any]:
    attempted = len(records)
    successful_records = [
        record for record in records
        if record.get("ok") and record.get("identity_status", "verified") == "verified"
    ]
    successful = len(successful_records)
    failed = attempted - successful
    planned = attempted if planned is None else planned
    completed = planned == attempted == successful and failed == 0
    metrics = [_record_metrics(record) for record in successful_records]
    prompts = [item.get("prompt_tokens") for item in metrics]
    cached = [item.get("cached_tokens") for item in metrics]
    uncached = [item.get("uncached_tokens") for item in metrics]
    completions = [item.get("completion_tokens") for item in metrics]
    reasoning = [item.get("reasoning_tokens") for item in metrics]
    cache_observable = completed and bool(metrics) and all(type(value) is int for value in prompts + cached)
    prompt_sum = sum(prompts) if completed and all(type(value) is int for value in prompts) else None
    cached_sum = sum(cached) if cache_observable else None
    uncached_sum = sum(uncached) if cache_observable else None
    output_sum = sum(completions) if completed and all(type(value) is int for value in completions) else None
    reasoning_sum = sum(reasoning) if completed and all(type(value) is int for value in reasoning) else None
    ttft_values = [record["ttft_ms"] for record in successful_records if isinstance(record.get("ttft_ms"), (int, float))]
    latency_values = [record["total_latency_ms"] for record in successful_records if isinstance(record.get("total_latency_ms"), (int, float))]
    timing_complete = completed and len(ttft_values) == successful
    latency_complete = completed and len(latency_values) == successful
    return {
        "planned": planned,
        "attempted": attempted,
        "successful": successful,
        "failed": failed,
        "completed": completed,
        "status": "completed" if completed else "failed" if failed else "incomplete",
        "requests": attempted,
        "prompt_tokens": prompt_sum,
        "cached_tokens": cached_sum,
        "uncached_tokens": uncached_sum,
        "cache_hit_rate": cached_sum / prompt_sum if cache_observable and prompt_sum else None,
        "cache_observable": cache_observable,
        "completion_tokens": output_sum,
        "reasoning_tokens": reasoning_sum,
        "ttft_mean_ms": _mean(ttft_values) if timing_complete else None,
        "ttft_p50_ms": _percentile(ttft_values, 0.50) if timing_complete else None,
        "ttft_p95_ms": _percentile(ttft_values, 0.95) if timing_complete else None,
        "total_latency_mean_ms": _mean(latency_values) if latency_complete else None,
        "total_latency_p50_ms": _percentile(latency_values, 0.50) if latency_complete else None,
        "total_latency_p95_ms": _percentile(latency_values, 0.95) if latency_complete else None,
        "model_switch_count": sum(1 for record in successful_records if record.get("model_switched")),
        "model_cache_stats": _model_cache_stats(successful_records) if completed else {},
    }


def _mock_transport(_url: str, model: str, _messages: list[dict[str, str]], _api_key: str, _timeout: float, **_kwargs: Any) -> dict[str, Any]:
    selected = decision = response_path = None
    for spec in MODEL_SPECS.values():
        if model == spec["router_model"]:
            selected = spec["selected_model"]
            decision = spec["decision"]
            response_path = "upstream"
            break
    return {
        "http_status": 200,
        "response_model": model,
        "request_id": "mock-request",
        "ttft_ms": 5.0,
        "first_reasoning_ms": None,
        "first_delta_ms": 5.0,
        "time_to_headers_ms": 1.0,
        "total_latency_ms": 8.0,
        "finish": "stop",
        "done": True,
        "content": "mock response",
        "router_selected_model": selected,
        "router_selected_decision": decision,
        "router_response_path": response_path,
        "usage": {"prompt_tokens": 1000, "completion_tokens": 10, "total_tokens": 1010, "prompt_tokens_details": {"cached_tokens": 750}},
    }


def _redact(text: str, secret: str) -> str:
    return text.replace(secret, "***REDACTED***") if secret else text


def _write_summary_csv(path: Path, records: list[dict[str, Any]], metadata: dict[str, Any]) -> None:
    fields = [
        "scope", "run_type", "target", "status", "planned", "attempted", "successful", "failed", "completed",
        "requests", "prompt_tokens", "cached_tokens", "uncached_tokens",
        "cache_hit_rate", "cache_observable", "completion_tokens", "reasoning_tokens",
        "ttft_mean_ms", "ttft_p50_ms", "ttft_p95_ms", "total_latency_mean_ms",
        "total_latency_p50_ms", "total_latency_p95_ms", "model_switch_count",
        "cache_observable_calls", "nonzero_hit_probability",
        "conditional_cached_tokens_sum", "conditional_cached_tokens_mean",
        "conditional_hit_rate", "unconditional_weighted_hit_rate",
    ]
    scopes = [("overall", records, metadata["planned_requests"])]
    for group in dict.fromkeys(row["group"] for row in records):
        scopes.append((group, [row for row in records if row["group"] == group], 4 * metadata["repeats"]))
    if summarize_records(records, planned=metadata["planned_requests"])["completed"]:
        for model_key in dict.fromkeys(row.get("model_key") for row in records if row.get("model_key")):
            scopes.append((f"model:{model_key}", [row for row in records if row.get("model_key") == model_key], len([row for row in records if row.get("model_key") == model_key])))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for scope, rows, planned in scopes:
            summary = summarize_records(rows, planned=planned)
            row = {
                "scope": scope,
                "run_type": metadata["run_type"],
                "target": metadata["target"],
                **{key: value for key, value in summary.items() if key != "model_cache_stats"},
            }
            if scope.startswith("model:"):
                row.update(summary["model_cache_stats"].get(scope.split(":", 1)[1], {}))
            writer.writerow(row)


def _write_markdown(path: Path, records: list[dict[str, Any]], summary: dict[str, Any], metadata: dict[str, Any]) -> None:
    switches = [row for row in records if row.get("model_switched")]
    lines = [
        "# Cache behavior report",
        "",
        f"Run type: **{metadata['run_type']}**",
        f"Run status: **{metadata.get('status', 'unknown')}**",
        f"Run ID: `{metadata['run_id']}`",
        f"Context target: {metadata['context_tokens']} tokens; repeats: {metadata['repeats']}; "
        f"planned/attempted/successful/failed: {summary['planned']}/{summary['attempted']}/{summary['successful']}/{summary['failed']}",
        "",
        "> Mock runs validate instrumentation only and are not evidence about Step Plan caching.",
        "",
        "## Official documentation",
        "",
        "No Step Plan cache-field guarantee is assumed. Only returned cache fields are observations.",
        "",
        "## Theory expectation",
        "",
        "Prefix reuse may depend on model identity, tools, message order, and serialization. This is a hypothesis, not a measurement.",
        "",
        "## Observations",
        "",
        f"- Cache statistics observable: **{summary['cache_observable']}**.",
        f"- Weighted cache hit rate: {summary['cache_hit_rate']}.",
        f"- Cached / uncached tokens: {summary['cached_tokens']} / {summary['uncached_tokens']}.",
        f"- TTFT mean / P95: {summary['ttft_mean_ms']} / {summary['ttft_p95_ms']} ms.",
        f"- End-to-end mean / P95: {summary['total_latency_mean_ms']} / {summary['total_latency_p95_ms']} ms.",
        f"- Model switches: {summary['model_switch_count']}.",
    ]
    if not summary["completed"]:
        lines.append("- Aggregate token/cache/latency metrics are suppressed because the run or group is incomplete.")
    if summary.get("model_cache_stats"):
        lines.append("- Per-model cache statistics:")
        for model_key, stats in summary["model_cache_stats"].items():
            lines.append(
                f"  - {model_key}: observable={stats['cache_observable_calls']}, "
                f"non-zero probability={stats['nonzero_hit_probability']}, "
                f"conditional cached mean={stats['conditional_cached_tokens_mean']}, "
                f"unconditional weighted hit={stats['unconditional_weighted_hit_rate']}."
            )
    if switches:
        lines.append("- Switch turns:")
        for row in switches:
            lines.append(f"  - {row['group']} turn {row['turn']}: {row['previous_model']} -> {row['model']}; cached={row['cached_tokens']}, uncached={row['uncached_tokens']}, TTFT={row['ttft_ms']} ms.")
    lines.extend([
        "",
        "## Unverified hypotheses",
        "",
        "- Flash may have cheaper cache misses.",
        "- Switching back may or may not recover the original prefix cache.",
        "- Short prompts can still be reasoning-heavy.",
        "",
        "## Limitations",
        "",
        "- Serial exploratory run; no quality grading or concurrent load.",
        "- Missing cache fields remain null, never zero.",
        "- Router usage passthrough is measured by `python -m step_router verify`, not this direct benchmark.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def _legacy_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{
        "group": row["group"],
        "turn": row["turn"],
        "model": row["model"],
        "model_key": row.get("model_key"),
        "provider_model": row.get("model"),
        "ok": row["ok"],
        "reason": row.get("reason", "cache"),
        "prompt": row["prompt_tokens"],
        "cached": row["cached_tokens"],
        "output": row["completion_tokens"],
        "reasoning": row["reasoning_tokens"],
        "first_reasoning_ms": row["first_reasoning_ms"],
        "first_content_ms": row["first_content_ms"],
        "ttft_ms": row["ttft_ms"],
        "elapsed_ms": row["total_latency_ms"],
        "switched": row["model_switched"],
        "public_cny": None,
        "error": row.get("error"),
    } for row in records]


def _html_summary(records: list[dict[str, Any]], metadata: dict[str, Any]) -> list[dict[str, Any]]:
    summary = []
    for group in dict.fromkeys(row["group"] for row in records):
        group_rows = [row for row in records if row["group"] == group]
        metrics = summarize_records(group_rows, planned=4 * metadata["repeats"])
        summary.append({
            "group": group,
            "strategy": LABELS.get(group, group),
            "requests": metrics["planned"],
            "ok": metrics["successful"],
            "switches": metrics["model_switch_count"],
            "hit_rate": metrics["cache_hit_rate"],
            "uncached": metrics["uncached_tokens"],
            "public_cny": None,
            "planned": metrics["planned"],
            "attempted": metrics["attempted"],
            "successful": metrics["successful"],
            "failed": metrics["failed"],
            "completed": metrics["completed"],
            "status": metrics["status"],
        })
    return summary


def _write_html(folder: Path, records: list[dict[str, Any]], metadata: dict[str, Any]) -> None:
    if not records:
        return
    rows = _legacy_rows(records)
    meta = {
        "version": "0.2.0",
        "run_id": metadata["run_id"],
        "command": "cache",
        "target": "cache-mock" if metadata["run_type"] == "mock" else "cache-" + metadata["target"],
        "planned": metadata["planned_requests"],
        "attempted": len(records),
        "successful": sum(1 for row in records if row.get("ok") and row.get("identity_status", "verified") == "verified"),
        "failed": sum(1 for row in records if not row.get("ok") or row.get("identity_status", "verified") != "verified"),
        "run_status": metadata.get("status", "completed"),
        "size_k": max(1, metadata["context_tokens"] // 1024),
    }
    write_html_report(folder, meta, rows, _html_summary(records, metadata))


def _write_pending(folder: Path, run_id: str, plan: list[dict[str, Any]], metadata: dict[str, Any]) -> dict[str, Any]:
    folder.mkdir(parents=True, exist_ok=False)
    metadata.update({"status": "pending", "attempted": 0, "successful": 0, "failed": 0, "completed": False})
    status = {
        "schema": "step_router.cache-run-status/v1",
        "status": "skipped_missing_env",
        "missing": ["STEP_PLAN_API_KEY"],
        "run_id": run_id,
        "planned_requests": len(plan),
        "context_tokens": metadata["context_tokens"],
        "repeats": metadata["repeats"],
    }
    (folder / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (folder / "turns.jsonl").write_text(json.dumps(status) + "\n", encoding="utf-8")
    _write_summary_csv(folder / "summary.csv", [], metadata)
    (folder / "report.md").write_text(
        "# Cache behavior report\n\nStatus: `skipped_missing_env`\n\n"
        f"Run ID: `{run_id}`; planned requests: {len(plan)}.\n\n"
        "No real request was sent. Cache and latency metrics are unobserved, not zero.\n",
        encoding="utf-8",
    )
    (folder / "report.html").write_text("<!doctype html><meta charset='utf-8'><h1>Step Router</h1><p>PENDING: STEP_PLAN_API_KEY missing</p>", encoding="utf-8")
    return {"status": "skipped_missing_env", "missing": ["STEP_PLAN_API_KEY"], "run_id": run_id, "planned_requests": len(plan), "folder": str(folder)}


def run_experiment(
    env: Mapping[str, str],
    output_dir: Path,
    context_tokens: int = 8192,
    repeats: int = 1,
    policies: bool = False,
    stream: bool = False,
    mock: bool = False,
    dry_run: bool = False,
    run_id: str | None = None,
    transport: Callable[..., dict[str, Any]] | None = None,
    target: str = "direct",
    groups: str | None = None,
    history_mode: str = "model",
    tool_output_turns: list[int] | None = None,
    tool_output_tokens: int = 1024,
    task_mode: str = "reasoning",
    reasoning_effort: str | None = None,
    lookahead_config: LookaheadConfig | None = None,
) -> dict[str, Any]:
    if target not in {"direct", "router"}:
        raise ValueError("target must be direct or router")
    if history_mode not in {"model", "fixed"}:
        raise ValueError("history_mode must be model or fixed")
    if task_mode not in {"reasoning", "information-extraction"}:
        raise ValueError("task_mode must be reasoning or information-extraction")
    if tool_output_tokens < 1:
        raise ValueError("tool_output_tokens must be positive")
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,119}", run_id):
        raise ValueError("Choose a short, filename-safe run ID")
    if context_tokens < 1 or repeats < 1:
        raise ValueError("Context and repeat counts must be positive")
    selected_groups = normalize_groups(groups, policies)
    if lookahead_config is not None and not isinstance(lookahead_config, LookaheadConfig):
        raise ValueError("lookahead_config must be a LookaheadConfig")
    if lookahead_config is None and "G" in selected_groups:
        lookahead_config = LookaheadConfig()
    plan = build_plan(
        context_tokens, repeats, run_id, policies=policies, groups=groups,
        task_mode=task_mode, tool_output_turns=tool_output_turns,
        tool_output_tokens=tool_output_tokens,
    )
    model_keys = _plan_model_keys(plan)
    if len(model_keys) > 1 and native_model_id(env, "step5") == native_model_id(env, "step37-flash"):
        raise ValueError("STEP5_MODEL_ID and STEP37_FLASH_MODEL_ID must differ for dual-model experiments")
    _validate_reasoning_effort(reasoning_effort, model_keys)
    timeout = float(env.get("STEPTHESIS_TIMEOUT_SECONDS", "120"))
    max_tokens = int(env.get("STEPTHESIS_MAX_TOKENS", "64"))
    temperature = float(env.get("STEPTHESIS_TEMPERATURE", "0"))
    config = {
        "target": target,
        "groups": selected_groups,
        "history_mode": history_mode,
        "task_mode": task_mode,
        "tool_output_turns": sorted(set(tool_output_turns or [])),
        "tool_output_tokens": tool_output_tokens,
        "reasoning_effort": reasoning_effort,
        "stream": stream,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if "G" in selected_groups:
        config["lookahead"] = lookahead_config.to_dict()
    if dry_run:
        return {"status": "dry_run", "run_id": run_id, "config": config, "plan": plan}
    output_dir.mkdir(parents=True, exist_ok=True)
    folder = output_dir / f"cache-{run_id}"
    metadata = {
        "schema": "step_router.cache-run/v1",
        "run_id": run_id,
        "command": "cache",
        "context_tokens": context_tokens,
        "repeats": repeats,
        "policies": policies,
        "run_type": "mock" if mock else "real",
        "planned_requests": len(plan),
        **config,
    }
    if mock:
        api_key = "mock-key"
    elif target == "direct":
        api_key = resolve_api_key(env)
    else:
        api_key = env.get("STEP_ROUTER_API_KEY", "").strip()
    if not mock and target == "direct" and not api_key:
        return _write_pending(folder, run_id, plan, metadata)
    if mock:
        base_url = "https://mock.invalid/step_plan/v1" if target == "direct" else "http://mock.invalid/v1"
    elif target == "direct":
        base_url = step_plan_base_url(env)
    else:
        base_url = router_base_url(env)
    url = chat_url(base_url)
    transport = transport or (_mock_transport if mock else request_chat)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for item in plan:
        grouped.setdefault((item["group"], item["repeat"]), []).append(item)
    records: list[dict[str, Any]] = []
    failed = False
    with (folder / "turns.jsonl").open("w", encoding="utf-8") as handle:
        for items in grouped.values():
            prefix_id = items[0]["prefix_id"]
            context = build_public_context(context_tokens, prefix_id)
            tasks = EXTRACTION_TASKS if task_mode == "information-extraction" else TASKS
            tool_turns = set(tool_output_turns or [])
            tool_output = build_tool_output(tool_output_tokens) if tool_turns else ""
            def user_content(turn: int) -> str:
                content = tasks[turn - 1]
                if turn in tool_turns:
                    content += "\n\n" + tool_output
                return content
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"{context}\n\n{user_content(1)}"},
            ]
            previous_model = None
            switches = 0
            previous_finished = None
            seen_logical: dict[str, int] = {}
            previous_prompt_tokens: int | None = None
            previous_message_count = 0
            lookahead_state = LookaheadState(lookahead_config) if items[0]["group"] == "G" else None
            for item in items:
                index = item["turn"] - 1
                estimated_input_tokens, estimated_input_delta_tokens, input_estimate_method = _estimate_input_tokens(
                    messages, previous_prompt_tokens, previous_message_count,
                )
                lookahead_details = None
                if item["group"] in {"E", "F"}:
                    decision = choose(item["group"], index, estimated_input_tokens, seen_logical)
                    model_key = "step5" if decision.model == STEP else "step37-flash"
                    reason = decision.reason
                elif item["group"] == "G":
                    previous_policy_model = None if previous_model is None else (STEP if previous_model == "step5" else FLASH)
                    decision, lookahead_details = lookahead_state.decide(
                        TRACE[index][0], estimated_input_tokens, previous_policy_model,
                    )
                    model_key = "step5" if decision.model == STEP else "step37-flash"
                    reason = decision.reason
                else:
                    model_key = item["model"]
                    reason = "fixed"
                policy_model = decision.model if item["group"] in {"E", "F"} else (STEP if model_key == "step5" else FLASH)
                native_model = native_model_id(env, model_key)
                request_model = native_model if target == "direct" else MODEL_SPECS[model_key]["router_model"]
                started = time.perf_counter()
                request_kwargs = {"max_tokens": max_tokens, "temperature": temperature, "stream": stream}
                if reasoning_effort is not None:
                    request_kwargs["reasoning_effort"] = reasoning_effort
                result = transport(url, request_model, messages, api_key, timeout, **request_kwargs)
                finished = time.perf_counter()
                usage = result.get("usage")
                metrics = result.get("usage_metrics") or extract_usage_metrics(usage)
                identity = validate_identity(
                    target=target,
                    logical_model=model_key,
                    requested_model=request_model,
                    native_model=native_model,
                    router_model=MODEL_SPECS[model_key]["router_model"],
                    selected_model=result.get("router_selected_model"),
                    selected_decision=result.get("router_selected_decision"),
                    response_model=result.get("response_model"),
                    response_path=result.get("router_response_path"),
                    expected_selected_model=MODEL_SPECS[model_key]["selected_model"] if target == "router" else None,
                    expected_decision=MODEL_SPECS[model_key]["decision"] if target == "router" else None,
                )
                transport_success = result.get("http_status") == 200 and not result.get("error")
                identity_verified = identity["status"] == "verified"
                generation_complete = (
                    result.get("done") is True
                    and result.get("finish") == "stop"
                    and bool(result.get("content", "").strip())
                )
                cache_observable = type(metrics.get("prompt_tokens")) is int and type(metrics.get("cached_tokens")) is int
                ok = transport_success and identity_verified and generation_complete
                switched = bool(ok and previous_model is not None and model_key != previous_model)
                if switched:
                    switches += 1
                if item["group"] == "F":
                    predicted = min(estimated_input_tokens, seen_logical.get(policy_model, 0))
                    cache_estimate_method = "previous_same_model_prompt_tokens"
                    cache_estimate_source = "previous_prompt_length"
                elif item["group"] == "G":
                    predicted = lookahead_details["expected_cached_tokens"][policy_model]
                    cache_estimate_method = "retention_weighted_previous_same_model_prompt_tokens"
                    cache_estimate_source = "retention_weighted_previous_prompt_length"
                else:
                    predicted = None
                    cache_estimate_method = None
                    cache_estimate_source = None
                record = {
                    "schema": "step_router.cache-request/v1",
                    "run_id": run_id,
                    "group": item["group"],
                    "repeat": item["repeat"],
                    "turn": item["turn"],
                    "model": native_model,
                    "model_key": model_key,
                    "request_model": request_model,
                    "selected_model": result.get("router_selected_model"),
                    "response_model": result.get("response_model"),
                    "identity_status": identity["status"],
                    "identity_errors": identity["errors"],
                    "mock": mock,
                    "observed": not mock,
                    "target": target,
                    "data_source": "mock" if mock else "router" if target == "router" else "step_plan_api",
                    "status": "ok" if ok else "error",
                    "ok": ok,
                    "reason": reason,
                    "prefix_id": prefix_id,
                    "context_tokens_target": context_tokens,
                    "history_message_count": len(messages),
                    "prompt_sha256": hashlib.sha256(json.dumps(messages, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                    "http_status": result.get("http_status"),
                    "finish_reason": result.get("finish"),
                    "done": result.get("done"),
                    "request_id": result.get("request_id"),
                    "request_url_path": result.get("request_url_path", "/step_plan/v1/chat/completions" if target == "direct" else "/v1/chat/completions"),
                    "router_selected_model": result.get("router_selected_model"),
                    "router_selected_decision": result.get("router_selected_decision"),
                    "router_response_path": result.get("router_response_path"),
                    "usage": usage,
                    "usage_metrics": metrics,
                    "prompt_tokens": metrics["prompt_tokens"],
                    "cached_tokens": metrics["cached_tokens"],
                    "uncached_tokens": metrics["uncached_tokens"],
                    "completion_tokens": metrics["completion_tokens"],
                    "reasoning_tokens": metrics["reasoning_tokens"],
                    "transport_success": transport_success,
                    "identity_verified": identity_verified,
                    "generation_complete": generation_complete,
                    "cache_observable": cache_observable,
                    "cache_hit_rate": metrics["cached_tokens"] / metrics["prompt_tokens"]
                    if cache_observable and metrics.get("prompt_tokens") else None,
                    "first_reasoning_ms": result.get("first_reasoning_ms"),
                    "first_content_ms": result.get("first_content_ms", result.get("ttft_ms")),
                    "ttft_ms": result.get("ttft_ms"),
                    "first_delta_ms": result.get("first_delta_ms"),
                    "time_to_headers_ms": result.get("time_to_headers_ms"),
                    "sse_first_data_ms": result.get("sse_first_data_ms"),
                    "sse_last_data_ms": result.get("sse_last_data_ms"),
                    "sse_data_span_ms": result.get("sse_data_span_ms"),
                    "total_latency_ms": result.get("total_latency_ms", result.get("latency_ms")),
                    "interval_since_previous_ms": round((started - previous_finished) * 1000, 3) if previous_finished else None,
                    "previous_model": previous_model,
                    "model_switched": switched,
                    "model_switch_count": switches,
                    "estimated_input_tokens": estimated_input_tokens,
                    "estimated_input_delta_tokens": estimated_input_delta_tokens,
                    "input_estimate_method": input_estimate_method,
                    "estimated_cached_tokens": predicted,
                    "cache_estimate_method": cache_estimate_method,
                    "lookahead": lookahead_details,
                    "predicted_cached_tokens": predicted,
                    "cache_estimate_source": cache_estimate_source,
                    "error": result.get("error"),
                }
                handle.write(_redact(json.dumps(record, ensure_ascii=False), api_key) + "\n")
                handle.flush()
                records.append(record)
                if ok:
                    previous_model = model_key
                    previous_finished = finished
                    if metrics["prompt_tokens"] is not None:
                        seen_logical[policy_model] = metrics["prompt_tokens"]
                        previous_prompt_tokens = metrics["prompt_tokens"]
                    else:
                        previous_prompt_tokens = None
                    if lookahead_state is not None:
                        lookahead_state.observe(policy_model, metrics["prompt_tokens"])
                    previous_message_count = len(messages)
                    if item["turn"] < 4:
                        assistant_content = FIXED_ASSISTANT[item["turn"] - 1] if history_mode == "fixed" else result.get("content", "")
                        messages.append({"role": "assistant", "content": assistant_content})
                        messages.append({"role": "user", "content": user_content(item["turn"] + 1)})
                if not ok:
                    failed = True
                    break
            if failed:
                break

    summary = summarize_records(records, planned=len(plan))
    status = "failed" if summary["failed"] or summary["attempted"] < summary["planned"] else "completed_mock" if mock else "completed"
    metadata.update({
        "status": status,
        "attempted": summary["attempted"],
        "successful": summary["successful"],
        "failed": summary["failed"],
        "completed": summary["completed"],
    })
    (folder / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    _write_html(folder, records, metadata)
    _write_summary_csv(folder / "summary.csv", records, metadata)
    _write_markdown(folder / "report.md", records, summary, metadata)
    return {
        "status": status,
        "run_id": run_id,
        "planned": summary["planned"],
        "attempted": summary["attempted"],
        "successful": summary["successful"],
        "failed": summary["failed"],
        "summary": summary,
        "folder": str(folder),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serial cache-aware routing experiment")
    parser.add_argument("--context-tokens", type=int, default=8192)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--policies", action="store_true", help="include E and F")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--run-id")
    parser.add_argument("--target", choices=["direct", "router"], default="direct")
    parser.add_argument("--groups", help="comma-separated subset of A-G")
    parser.add_argument("--history-mode", choices=["model", "fixed"], default="model")
    parser.add_argument("--tool-output-turns", default="", help="comma-separated turn numbers")
    parser.add_argument("--tool-output-tokens", type=int, default=1024)
    parser.add_argument("--task-mode", choices=["reasoning", "information-extraction"], default="reasoning")
    parser.add_argument("--reasoning-effort")
    parser.add_argument("--return-probability", type=float, default=0.5)
    parser.add_argument("--cache-retention-probability", type=float, default=0.9)
    parser.add_argument("--lookahead-weight", type=float, default=1.0)
    parser.add_argument("--expected-output-step5", type=int, default=32)
    parser.add_argument("--expected-output-flash", type=int, default=32)
    parser.add_argument("--minimum-switch-savings", type=float, default=0.0)
    args = parser.parse_args(argv)
    try:
        tool_output_turns = [int(value) for value in args.tool_output_turns.split(",") if value.strip()]
        lookahead_config = LookaheadConfig(
            return_probability=args.return_probability,
            cache_retention_probability=args.cache_retention_probability,
            lookahead_weight=args.lookahead_weight,
            expected_output_tokens_by_model={
                STEP: args.expected_output_step5,
                FLASH: args.expected_output_flash,
            },
            minimum_switch_savings=args.minimum_switch_savings,
        )
        result = run_experiment(
            load_project_env(ROOT), args.out, context_tokens=args.context_tokens, repeats=args.repeats,
            policies=args.policies, stream=args.stream, mock=args.mock, dry_run=args.dry_run, run_id=args.run_id,
            target=args.target, groups=args.groups, history_mode=args.history_mode,
            tool_output_turns=tool_output_turns, tool_output_tokens=args.tool_output_tokens,
            task_mode=args.task_mode, reasoning_effort=args.reasoning_effort,
            lookahead_config=lookahead_config,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] == "skipped_missing_env":
        return 2
    return 1 if result["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
