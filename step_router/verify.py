from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .client import request_chat
from .env import load_project_env
from .router import validate_config
from .settings import (
    router_base_url,
    MODEL_SPECS,
    chat_url,
    native_model_id,
    resolve_api_key,
    selected_model_keys,
    step_plan_base_url,
)

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_COMMIT = "c0f9cd78f2b98a755d35aed97d2bb61c5aa4eadf"
UPSTREAM_REMOTE_MAIN = "d7b6cb690ede3902d5ed486abf032c503b86a9d7"
MESSAGES = [
    {"role": "system", "content": "You are a precise coding assistant."},
    {"role": "user", "content": "Write a Python function merge_sorted_lists(a, b) that merges two sorted lists into one sorted list. Return only the function code."},
]
MARKER = "def merge_sorted_lists"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _redact(text: str, secret: str) -> str:
    return text.replace(secret, "***REDACTED***") if secret else text


def write_report(report: dict[str, Any], path: Path, api_key: str = "", router_key: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = _redact(json.dumps(report, ensure_ascii=False, indent=2), api_key)
    text = _redact(text, router_key)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text + "\n", encoding="utf-8")
    temporary.replace(path)


def _load_saved_models(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    if not isinstance(data, dict):
        return {}
    models = data.get("models")
    if not isinstance(models, dict):
        return {}
    return {key: value for key, value in models.items() if isinstance(value, dict)}


def _observable_usage_keys(usage: Any, prefix: str = "") -> set[str]:
    if not isinstance(usage, dict):
        return set()
    keys: set[str] = set()
    for name, value in usage.items():
        path = f"{prefix}.{name}" if prefix else str(name)
        if value is None:
            continue
        if isinstance(value, dict):
            keys.update(_observable_usage_keys(value, path))
        else:
            keys.add(path)
    return keys


def _usage_passthrough(direct_usage: Any, router_usage: Any) -> dict[str, Any]:
    direct_keys = _observable_usage_keys(direct_usage)
    router_keys = _observable_usage_keys(router_usage)
    if not direct_keys:
        return {"status": "unobservable", "direct_keys": [], "router_keys": sorted(router_keys), "fields_preserved": False}
    if not router_keys:
        return {"status": "missing", "direct_keys": sorted(direct_keys), "router_keys": [], "fields_preserved": False}
    preserved = direct_keys.issubset(router_keys)
    return {
        "status": "preserved" if preserved else "missing",
        "direct_keys": sorted(direct_keys),
        "router_keys": sorted(router_keys),
        "fields_preserved": preserved,
    }


def _baseline_error(record: Any, native_model: str, request_info: dict[str, Any]) -> str | None:
    if not isinstance(record, dict):
        return "missing direct baseline"
    if record.get("passed") is not True or record.get("http_status") != 200 or record.get("error"):
        return "direct baseline is not successful"
    if record.get("response_model") != native_model:
        return "direct baseline model does not match current provider model ID"
    request = record.get("request")
    if not isinstance(request, dict):
        return "direct baseline request metadata is missing"
    for field in ("model", "messages", "max_tokens", "temperature", "stream"):
        expected = native_model if field == "model" else request_info[field]
        if request.get(field) != expected:
            return f"direct baseline {field} is incompatible"
    checks = record.get("checks")
    if not isinstance(checks, dict) or not checks or not all(checks.values()):
        return "direct baseline checks are incomplete"
    return None


def run_verification(
    env: Mapping[str, str],
    result_path: Path,
    mode: str = "both",
    selected: str = "both",
    stream: bool = False,
) -> dict[str, Any]:
    if mode not in {"both", "direct", "router"}:
        raise ValueError("mode must be both, direct, or router")
    keys = selected_model_keys(selected)
    api_key = resolve_api_key(env)
    router_key = env.get("STEP_ROUTER_API_KEY", "").strip()
    missing = [] if api_key or mode == "router" else ["STEP_PLAN_API_KEY"]
    saved = _load_saved_models(result_path) if mode == "router" else {}
    report: dict[str, Any] = {
        "schema": "step_router.verification/v1",
        "started_at": _now(),
        "upstream_commit": UPSTREAM_COMMIT,
        "upstream_remote_main": UPSTREAM_REMOTE_MAIN,
        "mode": mode,
        "selected_models": keys,
        "status": "skipped_missing_env" if missing else "completed",
        "missing": missing,
        "models": {
            key: {
                "direct": {"path": f"A_direct_{key}", "status": "not_run"},
                "router": {"path": f"B_router_{key}", "status": "not_run"},
            }
            for key in keys
        },
        "summary": {},
    }
    if missing:
        for key in keys:
            if mode in {"both", "direct"}:
                report["models"][key]["direct"]["status"] = "skipped_missing_env"
            elif key in saved:
                report["models"][key]["direct"] = saved[key]["direct"]
            if mode in {"both", "router"}:
                report["models"][key]["router"]["status"] = "skipped_missing_env"
        report["summary"] = {
            "passed": False,
            "reason": "missing_environment",
            "direct_passed": {key: False if mode in {"both", "direct"} else None for key in keys},
            "router_passed": {key: False if mode in {"both", "router"} else None for key in keys},
            "reused_direct": [],
        }
        write_report(report, result_path)
        return report

    base_url = step_plan_base_url(env)
    router_base = router_base_url(env) if mode != "direct" else None
    timeout = float(env.get("STEPTHESIS_TIMEOUT_SECONDS", "120"))
    max_tokens = int(env.get("STEPTHESIS_MAX_TOKENS", "128"))
    temperature = float(env.get("STEPTHESIS_TEMPERATURE", "0"))
    request_info = {"messages": MESSAGES, "max_tokens": max_tokens, "temperature": temperature, "stream": stream}
    baseline_errors: dict[str, str] = {}
    if mode == "router":
        for key in keys:
            entry = saved.get(key)
            direct_baseline = entry.get("direct") if isinstance(entry, dict) else None
            error = _baseline_error(direct_baseline, native_model_id(env, key), request_info)
            if error:
                baseline_errors[key] = error
        if baseline_errors:
            for key in keys:
                entry = saved.get(key)
                if isinstance(entry, dict) and isinstance(entry.get("direct"), dict):
                    report["models"][key]["direct"] = entry["direct"]
            report["status"] = "baseline_incompatible"
            report["baseline_errors"] = baseline_errors
            report["summary"] = {
                "passed": False,
                "reason": "direct_baseline_missing_or_incompatible",
                "direct_passed": {key: None for key in keys},
                "router_passed": {key: None for key in keys},
                "reused_direct": [],
            }
            write_report(report, result_path, api_key, router_key)
            return report

    for key in keys:
        spec = MODEL_SPECS[key]
        native_model = native_model_id(env, key)
        direct = saved.get(key, {}).get("direct") if mode == "router" else None
        if mode in {"both", "direct"}:
            direct = request_chat(chat_url(base_url), native_model, MESSAGES, api_key, timeout, max_tokens=max_tokens, temperature=temperature, stream=stream)
            direct.update({
                "path": f"A_direct_{key}",
                "request": {**request_info, "model": native_model},
                "expected_backend_model": native_model,
                "expected_upstream_path": "/step_plan/v1/chat/completions",
            })
            direct["checks"] = {
                **direct.get("checks", {}),
                "http_ok": direct["http_status"] == 200 and not direct.get("error"),
                "content_nonempty": bool(direct.get("content", "").strip()),
                "marker_present": MARKER in direct.get("content", ""),
                "expected_backend_model": direct["response_model"] == native_model,
                "step_plan_path": direct["request_url_path"] == "/step_plan/v1/chat/completions",
            }
            direct["passed"] = all(direct["checks"].values())

        router = None
        if mode in {"both", "router"}:
            router = request_chat(
                chat_url(router_base), spec["router_model"], MESSAGES, router_key, timeout,
                extra_headers={"x-vsr-debug": "true", "x-vsr-probe": "1"},
                max_tokens=max_tokens, temperature=temperature, stream=stream,
            )
            router.update({
                "path": f"B_router_{key}",
                "request": {**request_info, "model": spec["router_model"]},
                "expected_backend_model": native_model,
                "expected_selected_model": spec["selected_model"],
                "expected_decision": spec["decision"],
                "upstream_path_evidence": "configuration_and_mock",
            })
            router["checks"] = {
                **router.get("checks", {}),
                "http_ok": router["http_status"] == 200 and not router.get("error"),
                "content_nonempty": bool(router.get("content", "").strip()),
                "marker_present": MARKER in router.get("content", ""),
                "expected_backend_model": router["response_model"] == native_model,
                "route_observed": (
                    router["router_selected_model"] == spec["selected_model"]
                    and router["router_selected_decision"] == spec["decision"]
                    and router["router_response_path"] == "upstream"
                ),
            }
            passthrough = _usage_passthrough(direct.get("usage") if isinstance(direct, dict) else None, router.get("usage"))
            router["usage_passthrough"] = passthrough
            router["checks"]["usage_fields_preserved"] = passthrough["status"] == "preserved"
            router["passed"] = all(router["checks"].values())

        report["models"][key] = {
            "direct": direct or {"path": f"A_direct_{key}", "status": "not_run"},
            "router": router or {"path": f"B_router_{key}", "status": "not_run"},
        }

    direct_passed = {key: report["models"][key]["direct"].get("passed") for key in keys}
    router_passed = {key: report["models"][key]["router"].get("passed") for key in keys}
    reused = [key for key in keys if mode == "router" and key in saved]
    passed = all(direct_passed.values()) if mode == "direct" else all(direct_passed[key] and router_passed[key] for key in keys)
    report["summary"] = {
        "passed": passed,
        "direct_passed": direct_passed,
        "router_passed": router_passed,
        "reused_direct": reused,
        "conclusion": "connectivity_and_observability_only",
    }
    if mode == "router" and any(key not in saved for key in keys):
        report["summary"]["reason"] = "direct_result_missing"
    report["finished_at"] = _now()
    write_report(report, result_path, api_key, router_key)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify direct and routed Step Plan connectivity")
    parser.add_argument("--check-only", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--direct-only", action="store_true")
    mode.add_argument("--router-only", action="store_true")
    parser.add_argument("--model", choices=["both", "step5", "step37-flash"], default="both")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--result", type=Path, default=ROOT / "results" / "real-connectivity.json")
    args = parser.parse_args(argv)
    env = load_project_env(ROOT)
    if args.check_only:
        result = validate_config(env)
        print(json.dumps(result, ensure_ascii=True, indent=2))
        return 0 if result["valid"] else 2
    selected_mode = "direct" if args.direct_only else "router" if args.router_only else "both"
    report = run_verification(env, args.result, mode=selected_mode, selected=args.model, stream=args.stream)
    print(json.dumps({"status": report["status"], "missing": report["missing"], "summary": report["summary"]}, ensure_ascii=False, indent=2))
    print(f"result={args.result}")
    if report["status"] == "skipped_missing_env":
        return 2
    return 0 if report["summary"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
