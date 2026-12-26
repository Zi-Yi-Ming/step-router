from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.error import URLError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.integration_mock import free_port, post_chat, read_records, summarize_response, wait_http
from step_router import router

OWNER_LABEL = "step_router.semantic_capture"
EXPLICIT_ALIASES = {
    "step-5": "step-5-explicit",
    "step-3.7-flash": "step-3.7-flash-explicit",
}
EXPLICIT_STATIC_ROUTES = {
    "step-5-explicit": ("step5-static", "step5"),
    "step-3.7-flash-explicit": ("flash-static", "step37-flash"),
}
LOGICAL_TO_PUBLIC = {"step5": "step-5", "step37-flash": "step-3.7-flash"}
WARMUP_STATES = [
    "Translate this sentence into English: 今天天气很好。",
    "Extract all email addresses from the following text.",
    "Design a backward-compatible migration for a multi-tenant database.",
]
SEMANTIC_READINESS_STATE = "Determine whether a retry-safe idempotent webhook handler requires medium or hard complexity."


def load_cases(path: Path, split: str = "all") -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = payload.get("cases") if isinstance(payload, dict) else payload
    if not isinstance(cases, list) or not all(isinstance(case, dict) for case in cases):
        raise ValueError("dataset must contain a cases list")
    ids = [case.get("id") for case in cases]
    if any(not isinstance(case_id, str) or not case_id for case_id in ids):
        raise ValueError("every case must have a non-empty string id")
    if len(ids) != len(set(ids)):
        raise ValueError("dataset case ids must be unique")
    if split != "all":
        cases = [case for case in cases if case.get("split") == split]
    return cases


def request_body_for_case(case: dict[str, Any], entrypoint: str = "step-router") -> dict[str, Any]:
    explicit = case.get("explicit_model")
    if explicit is not None and explicit not in EXPLICIT_ALIASES:
        raise ValueError(f"unsupported explicit_model: {explicit!r}")
    body: dict[str, Any] = {
        "model": EXPLICIT_ALIASES.get(explicit, entrypoint),
        "messages": json.loads(json.dumps(case.get("messages") or [], ensure_ascii=False)),
        "max_tokens": 64,
        "temperature": 0,
        "stream": False,
    }
    if case.get("tools"):
        body["tools"] = json.loads(json.dumps(case["tools"], ensure_ascii=False))
    return body


def public_model(headers: dict[str, str]) -> str:
    logical = headers.get("x-vsr-selected-model")
    try:
        return LOGICAL_TO_PUBLIC[logical]
    except KeyError as exc:
        raise ValueError(f"unexpected selected model: {logical!r}") from exc


def result_record(
    case_id: str,
    *,
    status: str,
    headers: dict[str, str] | None = None,
    latency_ms: float | None = None,
    provider_model: str | None = None,
    error: str | None = None,
    run_id: str | None = None,
    repeat_index: int = 0,
    requested_model: str | None = None,
    request_hash: str | None = None,
    upstream_request_hash: str | None = None,
    response_hash: str | None = None,
    response_model: str | None = None,
    http_status: int | None = None,
    upstream_log_index: int | None = None,
    failure_stage: str | None = None,
    execution_kind: str = "native_rule_with_mock_upstream",
    signal_status: str | None = None,
    fallback_used: bool | None = None,
) -> dict[str, Any]:
    headers = headers or {}
    selected = None
    if status == "ok":
        selected = public_model(headers)
    return {
        "id": case_id,
        "status": status,
        "selected_model": selected,
        "selected_decision": headers.get("x-vsr-selected-decision"),
        "latency_ms": latency_ms,
        "provider_model": provider_model,
        "source": "native-router-v0.5.0",
        "error": error,
        "run_id": run_id,
        "repeat_index": repeat_index,
        "requested_model": requested_model,
        "request_hash": request_hash,
        "upstream_request_hash": upstream_request_hash,
        "response_hash": response_hash,
        "response_model": response_model,
        "response_path": headers.get("x-vsr-response-path"),
        "http_status": http_status,
        "upstream_log_index": upstream_log_index,
        "failure_stage": failure_stage,
        "signal_status": signal_status,
        "fallback_used": fallback_used,
        "execution_kind": execution_kind,
        "upstream_kind": "mock",
        "real_step_plan": False,
        "is_simulated": False,
        "routing_status": "ok" if status == "ok" else status,
        "upstream_status": "ok" if status == "ok" else None,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def git_sha() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    return result.stdout.strip() if result.returncode == 0 else None


def docker_version() -> str | None:
    result = subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def image_id() -> str | None:
    result = subprocess.run(
        ["docker", "image", "inspect", router.IMAGE, "--format", "{{.Id}}"],
        capture_output=True, text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def error_status(exc: Exception) -> str:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return "timeout"
    if isinstance(exc, URLError) and isinstance(exc.reason, (TimeoutError, socket.timeout)):
        return "timeout"
    return "error"


def wait_runtime_ready(container_name: str, timeout: float = 180.0, poll_interval: float = 0.5) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = subprocess.run(
            ["docker", "logs", container_name], capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        if result.returncode == 0:
            for line in (result.stdout + "\n" + result.stderr).splitlines():
                if "deployment_readiness_changed" not in line:
                    continue
                try:
                    payload = json.loads(line[line.index("{"):])
                except (ValueError, json.JSONDecodeError):
                    continue
                if payload.get("ready") is True and payload.get("state") == "ready":
                    return True
        time.sleep(poll_interval)
    raise TimeoutError(f"model runtime readiness timeout: {container_name}")


def save_container_logs(container_name: str, path: Path) -> None:
    result = subprocess.run(
        ["docker", "logs", container_name], capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    separator = "" if not result.stdout or result.stdout.endswith("\n") else "\n"
    path.write_text(result.stdout + separator + result.stderr, encoding="utf-8")


def router_replay_events(container_name: str) -> list[dict[str, Any]]:
    result = subprocess.run(
        ["docker", "logs", container_name], capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    events = []
    for line in (result.stdout + "\n" + result.stderr).splitlines():
        try:
            payload = json.loads(line)
        except (ValueError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict) and payload.get("msg") == "router_replay_complete":
            events.append(payload)
    return events


def validate_semantic_replay_event(
    event: dict[str, Any], selected_decision: str, selected_model: str,
) -> dict[str, Any]:
    if event.get("msg") != "router_replay_complete" or event.get("original_model") != "step-router-semantic":
        raise ValueError("semantic replay event is missing or has the wrong entrypoint")
    values = event.get("signal_values") or {}
    labels = ("easy", "medium", "hard")
    probabilities = {label: values.get(f"complexity:difficulty:{label}") for label in labels}
    if any(
        not isinstance(value, (int, float)) or isinstance(value, bool)
        or not math.isfinite(value) or not 0 <= value <= 1
        for value in probabilities.values()
    ):
        raise ValueError("semantic complexity signal is missing a valid class-probability vector")
    predicted = max(labels, key=lambda label: probabilities[label])
    expected_by_decision = {"flash-easy": "easy", "step5-hard": "hard", "step5-default": "medium"}
    if selected_decision not in expected_by_decision or predicted != expected_by_decision[selected_decision]:
        raise ValueError("semantic decision does not match the complexity argmax")
    if event.get("decision") != selected_decision or event.get("selected_model") != selected_model:
        raise ValueError("semantic replay event does not match the observed routing headers")
    return {
        "status": "ok",
        "predicted_difficulty": predicted,
        "probabilities": probabilities,
        "fallback_used": False,
    }


def start_capture_router(
    env: dict[str, str],
    container_name: str,
    config_dir: Path,
    template_path: Path,
    host_port: int,
    run_id: str,
) -> int:
    return router.start_router(
        env,
        container_name,
        config_dir=config_dir,
        template_path=template_path,
        host_port=host_port,
        labels={OWNER_LABEL: run_id},
    )


def capture_one(
    port: int,
    case: dict[str, Any],
    mock_log: Path,
    run_id: str,
    entrypoint: str = "step-router",
    repeat_index: int = 0,
    container_name: str | None = None,
) -> dict[str, Any]:
    before = len(read_records(mock_log))
    body = request_body_for_case(case, entrypoint=entrypoint)
    request_hash = canonical_hash(body)
    requested_model = body["model"]
    semantic = requested_model == "step-router-semantic"
    execution_kind = (
        "native_model_runtime_with_mock_upstream"
        if semantic
        else "native_rule_with_mock_upstream"
    )
    before_events = len(router_replay_events(container_name)) if semantic and container_name else None
    started = time.perf_counter()
    try:
        try:
            status, headers, raw = post_chat(port, body)
        finally:
            latency_ms = (time.perf_counter() - started) * 1000.0
        records = read_records(mock_log)
        if len(records) != before + 1:
            raise ValueError(f"expected one mock request, got {len(records) - before}")
        mock = records[-1]
        summary = summarize_response(raw, stream=False)
        if status != 200 or summary.get("error"):
            raise ValueError(f"router returned HTTP {status} or an error response")
        if headers.get("x-vsr-response-path") != "upstream":
            raise ValueError("router response path is not upstream")
        selected = public_model(headers)
        expected_provider = {"step-5": "mock-step-5", "step-3.7-flash": "mock-flash"}[selected]
        if mock.get("model") != expected_provider:
            raise ValueError(f"mock model {mock.get('model')!r} does not match {selected!r}")
        if summary.get("model") != expected_provider:
            raise ValueError(f"response model {summary.get('model')!r} does not match {selected!r}")
        signal_status = None
        fallback_used = None
        if semantic:
            if container_name is None or before_events is None:
                raise ValueError("semantic capture requires a container name")
            new_events = router_replay_events(container_name)[before_events:]
            event = next((item for item in reversed(new_events) if item.get("msg") == "router_replay_complete"), None)
            if event is None:
                raise ValueError("semantic replay event is missing")
            try:
                signal = validate_semantic_replay_event(
                    event, headers.get("x-vsr-selected-decision"), headers.get("x-vsr-selected-model"),
                )
            except ValueError:
                signal_status = "missing" if not event.get("signal_values") else "invalid"
                return result_record(
                    case["id"], status="error", headers=headers, latency_ms=latency_ms,
                    provider_model=mock.get("model"), run_id=run_id, requested_model=body["model"],
                    request_hash=request_hash, failure_stage="semantic_signal_validation",
                    execution_kind=execution_kind, repeat_index=repeat_index,
                    signal_status=signal_status,
                    fallback_used=headers.get("x-vsr-selected-decision") == "step5-default",
                    error="semantic complexity signal is missing, invalid, or inconsistent with the selected decision",
                )
            signal_status = signal["status"]
            fallback_used = signal["fallback_used"]
        elif requested_model in EXPLICIT_STATIC_ROUTES:
            expected_decision, expected_selected = EXPLICIT_STATIC_ROUTES[requested_model]
            if (
                headers.get("x-vsr-selected-decision") != expected_decision
                or headers.get("x-vsr-selected-model") != expected_selected
            ):
                raise ValueError("explicit router response does not match the requested static model")
            signal_status = "not_applicable"
            fallback_used = False
        return result_record(
            case["id"], status="ok", headers=headers, latency_ms=latency_ms, provider_model=mock.get("model"),
            run_id=run_id, requested_model=body["model"], request_hash=request_hash,
            upstream_request_hash=canonical_hash(mock.get("body")),
            response_hash=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
            response_model=summary.get("model"), http_status=status, upstream_log_index=before,
            execution_kind=execution_kind, repeat_index=repeat_index,
            signal_status=signal_status, fallback_used=fallback_used,
        )
    except Exception as exc:
        return result_record(
            case["id"], status=error_status(exc), latency_ms=latency_ms, error=f"{type(exc).__name__}: {exc}",
            run_id=run_id, requested_model=body["model"], request_hash=request_hash,
            failure_stage="routing_or_upstream_validation", execution_kind=execution_kind,
            repeat_index=repeat_index,
        )


def run_warmup(
    port: int,
    cases: list[dict[str, Any]],
    mock_log: Path,
    run_id: str,
    entrypoint: str,
    count: int,
    container_name: str | None = None,
) -> list[dict[str, Any]]:
    if type(count) is not int or not 0 <= count <= len(cases):
        raise ValueError(f"warmup must be between 0 and {len(cases)}")
    records = []
    for case in cases[:count]:
        record = capture_one(
            port, case, mock_log, run_id, entrypoint=entrypoint, repeat_index=0,
            container_name=container_name,
        )
        if record["status"] != "ok":
            raise RuntimeError(f"warmup failed for {case['id']}: {record.get('error')}")
        records.append(record)
    return records


def wait_semantic_signal_ready(
    container_name: str,
    port: int,
    mock_log: Path,
    run_id: str,
    entrypoint: str,
    timeout: float = 60.0,
    poll_interval: float = 0.5,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    probe = {
        "id": "semantic-ready-probe",
        "messages": [{"role": "user", "content": SEMANTIC_READINESS_STATE}],
        "tools": [],
    }
    attempts = 0
    while time.monotonic() < deadline:
        attempts += 1
        record = capture_one(
            port, probe, mock_log, run_id, entrypoint=entrypoint, repeat_index=0,
            container_name=container_name,
        )
        if record["status"] == "ok" and record.get("signal_status") == "ok":
            record["probe_attempts"] = attempts
            return record
        time.sleep(poll_interval)
    raise TimeoutError(f"semantic signal readiness timeout: {container_name}")


def run_capture(
    dataset: Path,
    output_dir: Path,
    split: str,
    run_id: str,
    template_path: Path = ROOT / "config" / "router.yaml",
    entrypoint: str = "step-router",
    warmup: int = 0,
    repeat_index: int = 0,
) -> dict[str, Any]:
    cases = load_cases(dataset, split)
    if not cases:
        raise ValueError(f"no cases found for split {split!r}")
    output_dir.mkdir(parents=True, exist_ok=False)
    predictions_path = output_dir / "r2-native.jsonl"
    mock_log = output_dir / "mock-requests.jsonl"
    container_name = f"step-router-semantic-{run_id[:12]}"
    mock_port = free_port()
    router_port = free_port()
    mock = None
    container_started = False
    cleanup_ok = True
    warmup_records: list[dict[str, Any]] = []
    readiness_record: dict[str, Any] | None = None
    router_started = None
    semantic_ready_ms = None
    try:
        with tempfile.TemporaryDirectory(prefix="step-router-semantic-") as tmp:
            config_dir = Path(tmp) / "config"
            config_dir.mkdir()
            mock = subprocess.Popen(
                [sys.executable, str(ROOT / "scripts" / "mock_step_plan.py"), "--port", str(mock_port), "--record", str(mock_log)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            try:
                wait_http(f"http://127.0.0.1:{mock_port}/health", 15)
                env = {
                    "STEP_PLAN_BASE_URL": f"http://host.docker.internal:{mock_port}/step_plan/v1",
                    "STEP_PLAN_PROTOCOL": "http",
                    "STEP_PLAN_API_KEY": "validation-only",
                    "STEP5_MODEL_ID": "mock-step-5",
                    "STEP37_FLASH_MODEL_ID": "mock-flash",
                }
                rendered = router.render_config(template_path, config_dir / "router.runtime.yaml", env)
                (output_dir / "router.runtime.yaml").write_text(rendered.read_text(encoding="utf-8"), encoding="utf-8")
                container_started = True
                router_started = time.perf_counter()
                if start_capture_router(
                    env, container_name, config_dir, template_path, router_port, run_id,
                ) != 0:
                    raise RuntimeError("router startup failed")
                wait_http(f"http://127.0.0.1:{router_port}/v1/models", 120)
                if "model_catalog:" in template_path.read_text(encoding="utf-8"):
                    wait_runtime_ready(container_name, timeout=180)
                    if entrypoint == "step-router-semantic":
                        readiness_record = wait_semantic_signal_ready(
                            container_name, router_port, mock_log, run_id, entrypoint,
                        )
                        semantic_ready_ms = (time.perf_counter() - router_started) * 1000.0
                warmup_cases = [
                    {"id": f"warmup-{index}", "messages": [{"role": "user", "content": state}], "tools": []}
                    for index, state in enumerate(WARMUP_STATES)
                ]
                warmup_records = run_warmup(
                    router_port, warmup_cases, mock_log, run_id, entrypoint, warmup,
                    container_name=container_name,
                )
                with predictions_path.open("w", encoding="utf-8") as handle:
                    for case in cases:
                        record = capture_one(
                            router_port, case, mock_log, run_id, entrypoint=entrypoint,
                            repeat_index=repeat_index, container_name=container_name,
                        )
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                        handle.flush()
            finally:
                try:
                    if container_started:
                        save_container_logs(container_name, output_dir / "router.log")
                        cleanup_ok = router.cleanup_owned_container(container_name, OWNER_LABEL, run_id)
                finally:
                    if mock is not None:
                        try:
                            mock.terminate()
                        finally:
                            try:
                                mock.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                mock.kill()
                                mock.wait()
        if not cleanup_ok:
            raise RuntimeError("router container cleanup failed")
        records = read_records(predictions_path)
        metadata = {
            "status": "completed",
            "run_id": run_id,
            "git_sha": git_sha(),
            "dataset": str(dataset.resolve()),
            "dataset_sha256": sha256_file(dataset),
            "split": split,
            "case_count": len(cases),
            "successful": sum(row["status"] == "ok" for row in records),
            "failed": sum(row["status"] != "ok" for row in records),
            "router_image": router.IMAGE,
            "router_image_id": image_id(),
            "router_config_sha256": sha256_file(output_dir / "router.runtime.yaml"),
            "template": str(template_path.resolve()),
            "template_sha256": sha256_file(template_path),
            "entrypoint": entrypoint,
            "repeat_index": repeat_index,
            "semantic_readiness_probe": (
                {
                    "status": readiness_record["status"],
                    "latency_ms": readiness_record["latency_ms"],
                    "probe_attempts": readiness_record.get("probe_attempts"),
                    "router_start_to_semantic_ready_ms": semantic_ready_ms,
                }
                if readiness_record is not None else None
            ),
            "first_measured_request_ms": records[0]["latency_ms"] if records else None,
            "warmup_requests": len(warmup_records),
            "warmup_latency_ms": [record["latency_ms"] for record in warmup_records],
            "capture_script_sha256": sha256_file(Path(__file__)),
            "mock_script_sha256": sha256_file(ROOT / "scripts" / "mock_step_plan.py"),
            "docker_server_version": docker_version(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "backend": "local Mock Step Plan; no real inference API",
            "production_config_modified": False,
            "router_log": "router.log",
            "router_log_sha256": sha256_file(output_dir / "router.log"),
            "predictions_sha256": sha256_file(predictions_path),
        }
        (output_dir / "capture.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        return metadata
    except Exception:
        output_dir.mkdir(parents=True, exist_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Capture real v0.5.0 native routing decisions against a local mock backend")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["all", "development", "test"], default="all")
    parser.add_argument("--template", type=Path, default=ROOT / "config" / "router.yaml")
    parser.add_argument("--entrypoint", default="step-router")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeat-index", type=int, default=0)
    parser.add_argument("--run-id")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.repeat_index < 0:
        parser.error("--repeat-index must be non-negative")
    cases = load_cases(args.dataset, args.split)
    if args.dry_run:
        print(json.dumps({
            "status": "dry_run",
            "dataset_sha256": sha256_file(args.dataset),
            "split": args.split,
            "template": str(args.template.resolve()),
            "entrypoint": args.entrypoint,
            "warmup": args.warmup,
            "repeat_index": args.repeat_index,
            "requests": [{"id": case["id"], "model": request_body_for_case(case, args.entrypoint)["model"]} for case in cases],
        }, ensure_ascii=False, indent=2))
        return 0
    run_id = args.run_id or uuid.uuid4().hex
    metadata = run_capture(
        args.dataset, args.output_dir, args.split, run_id,
        template_path=args.template, entrypoint=args.entrypoint,
        warmup=args.warmup, repeat_index=args.repeat_index,
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0 if metadata["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
