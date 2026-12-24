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
FIXED_SNIPPETS = [
    "def parse_config(raw):\n    return {line.split('=', 1)[0]: line.split('=', 1)[1] for line in raw.splitlines() if '=' in line}\n",
    "class RouterContext:\n    def __init__(self, request_id, messages):\n        self.request_id = request_id\n        self.messages = messages\n",
    "Tool output: tests/test_router.py::test_prefix_cache FAILED expected=128 actual=0\n",
    "Design note: prefix identity includes model id, tool schema, message order, and serialized system prompt.\n",
    "def select_model(features):\n    if features['complexity'] > 0.7:\n        return 'step-5'\n    return 'step-3.7-flash'\n",
    "Operational note: cache statistics are provider-specific and must be treated as missing unless explicitly returned.\n",
]


def build_plan(context_tokens: int, repeats: int, run_id: str, policies: bool = False) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    for repeat in range(repeats):
        for group, sequence in GROUPS.items():
            prefix_id = hashlib.sha256(f"{run_id}:{group}:{repeat}".encode()).hexdigest()[:16]
            for turn, model in enumerate(sequence, start=1):
                plan.append({"run_id": run_id, "group": group, "repeat": repeat, "turn": turn, "model": model, "prefix_id": prefix_id, "context_tokens_target": context_tokens})
        if policies:
            for group in ("E", "F"):
                prefix_id = hashlib.sha256(f"{run_id}:{group}:{repeat}".encode()).hexdigest()[:16]
                for turn in range(1, 5):
                    model = (STEP if TRACE[turn - 1][0] >= 0.7 else FLASH) if group == "E" else "dynamic"
                    plan.append({"run_id": run_id, "group": group, "repeat": repeat, "turn": turn, "model": model, "prefix_id": prefix_id, "context_tokens_target": context_tokens})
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


def _mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 3) if values else None


def _percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = round((len(ordered) - 1) * quantile)
    return round(ordered[index], 3)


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
    metrics = [record.get("usage_metrics") or extract_usage_metrics(record.get("usage")) for record in successful_records]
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
        "total_latency_ms": 8.0,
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
    ]
    scopes = [("overall", records, metadata["planned_requests"])]
    for group in dict.fromkeys(row["group"] for row in records):
        scopes.append((group, [row for row in records if row["group"] == group], 4 * metadata["repeats"]))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for scope, rows, planned in scopes:
            writer.writerow({
                "scope": scope,
                "run_type": metadata["run_type"],
                "target": metadata["target"],
                **summarize_records(rows, planned=planned),
            })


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
) -> dict[str, Any]:
    if target not in {"direct", "router"}:
        raise ValueError("target must be direct or router")
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,119}", run_id):
        raise ValueError("Choose a short, filename-safe run ID")
    if context_tokens < 1 or repeats < 1:
        raise ValueError("Context and repeat counts must be positive")
    if native_model_id(env, "step5") == native_model_id(env, "step37-flash"):
        raise ValueError("STEP5_MODEL_ID and STEP37_FLASH_MODEL_ID must differ for dual-model experiments")
    plan = build_plan(context_tokens, repeats, run_id, policies=policies)
    if dry_run:
        return {"status": "dry_run", "run_id": run_id, "plan": plan}
    output_dir.mkdir(parents=True, exist_ok=True)
    folder = output_dir / f"cache-{run_id}"
    metadata = {
        "schema": "step_router.cache-run/v1",
        "run_id": run_id,
        "command": "cache",
        "context_tokens": context_tokens,
        "repeats": repeats,
        "policies": policies,
        "stream": stream,
        "run_type": "mock" if mock else "real",
        "target": target,
        "planned_requests": len(plan),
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
    timeout = float(env.get("STEPTHESIS_TIMEOUT_SECONDS", "120"))
    max_tokens = int(env.get("STEPTHESIS_MAX_TOKENS", "64"))
    temperature = float(env.get("STEPTHESIS_TEMPERATURE", "0"))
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
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"{context}\n\n{TASKS[0]}"},
            ]
            previous_model = None
            switches = 0
            previous_finished = None
            seen_logical: dict[str, int] = {}
            estimate = context_tokens
            for item in items:
                index = item["turn"] - 1
                if item["group"] in {"E", "F"}:
                    decision = choose(item["group"], index, estimate, seen_logical)
                    model_key = "step5" if decision.model == STEP else "step37-flash"
                    reason = decision.reason
                else:
                    model_key = item["model"]
                    reason = "fixed"
                policy_model = decision.model if item["group"] in {"E", "F"} else (STEP if model_key == "step5" else FLASH)
                native_model = native_model_id(env, model_key)
                request_model = native_model if target == "direct" else MODEL_SPECS[model_key]["router_model"]
                started = time.perf_counter()
                result = transport(url, request_model, messages, api_key, timeout, max_tokens=max_tokens, temperature=temperature, stream=stream)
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
                transport_ok = result.get("http_status") == 200 and not result.get("error") and bool(result.get("content", "").strip())
                ok = transport_ok and identity["status"] == "verified"
                switched = bool(ok and previous_model is not None and model_key != previous_model)
                if switched:
                    switches += 1
                predicted = seen_logical.get(policy_model, 0) if item["group"] == "F" else None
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
                    "first_reasoning_ms": result.get("first_reasoning_ms"),
                    "first_content_ms": result.get("first_content_ms", result.get("ttft_ms")),
                    "ttft_ms": result.get("ttft_ms"),
                    "total_latency_ms": result.get("total_latency_ms", result.get("latency_ms")),
                    "interval_since_previous_ms": round((started - previous_finished) * 1000, 3) if previous_finished else None,
                    "previous_model": previous_model,
                    "model_switched": switched,
                    "model_switch_count": switches,
                    "predicted_cached_tokens": predicted,
                    "cache_estimate_source": "previous_prompt_length" if predicted is not None else None,
                    "error": result.get("error"),
                }
                handle.write(_redact(json.dumps(record, ensure_ascii=False), api_key) + "\n")
                handle.flush()
                records.append(record)
                if ok:
                    messages.append({"role": "assistant", "content": result.get("content", "")})
                    if item["turn"] < 4:
                        messages.append({"role": "user", "content": TASKS[item["turn"]]})
                    previous_model = model_key
                    previous_finished = finished
                    if metrics["prompt_tokens"] is not None:
                        seen_logical[policy_model] = metrics["prompt_tokens"]
                        estimate = metrics["prompt_tokens"] + 32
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
    args = parser.parse_args(argv)
    result = run_experiment(
        load_project_env(ROOT), args.out, context_tokens=args.context_tokens, repeats=args.repeats,
        policies=args.policies, stream=args.stream, mock=args.mock, dry_run=args.dry_run, run_id=args.run_id,
        target=args.target,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] == "skipped_missing_env":
        return 2
    return 1 if result["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
