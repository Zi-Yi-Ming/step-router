from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.capture_native_semantic_routing import canonical_hash, git_sha, load_cases, sha256_file

MODEL_ID = "vllm-sr/Decision-2.0-Kai-0.6B"
MODEL_REVISION = "cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764"
EXPECTED_MODEL_SHA256 = "bb806f31a14d4532a1b5e00984442128f47f46cbbc68e57e7623327c81cfb983"
EXPECTED_MANIFEST_SHA256 = "ca7bf2cff1494a5bfc51f4271f52557da0f3ce3b6f0f6e7a2b4118cb4965e92e"
MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "kai": {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "manifest_sha256": EXPECTED_MANIFEST_SHA256,
        "native_files": [
            "backbone/config.json",
            "backbone/model.safetensors",
            "chat_template.jinja",
            "decision_config.json",
            "decision_head.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
        ],
        "family": "decision2",
        "parameters": 597103104,
        "supports_direct": True,
    },
    "vela": {
        "model_id": "vllm-sr/Vela-2.0-0.3B",
        "revision": "a3209a50dc3ebd7e3b7520440d8fba666000f4c4",
        "model_sha256": "7e786f91413961d76a8b85318f70fea1509124fe33709a8c12d6badf8d2ccda4",
        "native_files": [
            "calibration.json",
            "config.json",
            "model.safetensors",
            "tokenizer.json",
        ],
        "family": "vela2",
        "parameters": 309114371,
        "device": "cpu",
        "dtype": "float32",
        "supports_direct": False,
    },
    "pico": {
        "model_id": "vllm-sr/vela3.1-pico-150m",
        "revision": "dad77ad7a83c884b3e608a58c13cf25beba00803",
        "model_sha256": "d3421c0e7d3510bb438179369402a6e1c6ada6bdab7aa217e630e4dee380c268",
        "native_files": [
            "config.json",
            "model.safetensors",
            "router_questions.json",
            "tokenizer.json",
            "vela3_config.json",
        ],
        "family": "vela3_pico",
        "parameters": 153207299,
        "device": "cpu",
        "dtype": "float32",
        "question_types": ["choice", "noul", "span"],
        "supports_direct": False,
    },
}
CLASS_ORDER = ["easy", "medium", "hard"]
WARMUP_STATES = [
    "Translate this sentence into English: 今天天气很好。",
    "Extract all email addresses from the following text.",
    "Design a backward-compatible migration for a multi-tenant database.",
]


def get_model_profile(name: str) -> dict[str, Any]:
    try:
        return MODEL_PROFILES[name]
    except KeyError as exc:
        raise ValueError(f"unsupported model profile: {name!r}") from exc


def profile_for_args(args: argparse.Namespace) -> tuple[str, dict[str, Any]]:
    name = getattr(args, "model_profile", "kai")
    return name, get_model_profile(name)


def identity_for_profile(profile: dict[str, Any]) -> dict[str, Any]:
    identity = {
        field: profile[field]
        for field in ("model_id", "revision", "model_sha256")
    }
    if profile.get("manifest_sha256"):
        identity["manifest_sha256"] = profile["manifest_sha256"]
    return identity


def repeat_index_for_args(args: argparse.Namespace) -> int:
    repeat_index = getattr(args, "repeat_index", None)
    return 0 if repeat_index is None else repeat_index


def state_for_case(case: dict[str, Any], view: str) -> Any:
    messages = case.get("messages") or []
    if view == "request-json":
        return {"messages": messages, "tools": case.get("tools") or []}
    if view != "current-user":
        raise ValueError(f"unsupported input view: {view!r}")
    for message in reversed(messages):
        if message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str) and content:
                return content
    raise ValueError("case has no non-empty user message")


def complexity_question(profile: str = "custom") -> dict[str, Any]:
    if profile == "upstream-canonical":
        return {
            "type": "choice",
            "instructions": "How difficult is this request to answer well?",
            "criteria": {
                "easy": "straightforward retrieval, rewriting or formatting",
                "medium": "several steps of reasoning or a moderate amount of code or analysis",
                "hard": "advanced multi-step reasoning or specialized expertise",
            },
        }
    if profile != "custom":
        raise ValueError(f"unsupported question profile: {profile!r}")
    return {
        "type": "choice",
        "instructions": (
            "Classify the difficulty of completing the Coding Agent request. "
            "Judge the work actually required, not prompt length, language, or isolated keywords. "
            "判断完成该 Coding Agent 请求所需的工作难度，不要依据长度、语言或孤立关键词。"
        ),
        "criteria": {
            "easy": (
                "Independent lookup, explicit conversion, simple execution, or limited reasoning. "
                "独立检索、明确转换、简单执行或有限推理。"
            ),
            "medium": (
                "Multi-step understanding, moderate code analysis, local implementation, or context understanding. "
                "多步理解、一定代码分析、局部实现或上下文理解。"
            ),
            "hard": (
                "Complex reasoning, multiple constraints, systematic analysis, cross-module work, or rigorous planning. "
                "复杂推理、多约束满足、系统分析、跨模块协作或严谨规划。"
            ),
        },
    }


def parse_answer(
    case_id: str,
    answer: dict[str, Any],
    *,
    latency_ms: float,
    input_tokens: int,
    model_id: str = MODEL_ID,
    revision: str = MODEL_REVISION,
    confidence_definition: str = "normalized_entropy_1_minus_H_over_log_K",
) -> dict[str, Any]:
    error = answer.get("error")
    choice = answer.get("choice")
    probabilities = answer.get("probabilities")
    status = "ok" if not error and choice in CLASS_ORDER and isinstance(probabilities, dict) else "unavailable"
    return {
        "id": case_id,
        "status": status,
        "difficulty": choice if status == "ok" else None,
        "confidence": answer.get("confidence") if status == "ok" else None,
        "confidence_definition": confidence_definition,
        "probabilities": probabilities if status == "ok" else None,
        "class_order": CLASS_ORDER,
        "model_id": model_id,
        "revision": revision,
        "latency_ms": latency_ms,
        "input_tokens": input_tokens,
        "output_tokens": 0,
        "truncated": False,
        "truncation_policy": "none; over-budget input returns max_length_exceeded",
        "execution_kind": "real_model_inference",
        "is_simulated": False,
        "error": error or (None if status == "ok" else "invalid_model_output"),
    }


def systemone_body(case: dict[str, Any], view: str, question_profile: str = "custom") -> dict[str, Any]:
    return {
        "state": state_for_case(case, view),
        "questions": {"complexity": complexity_question(question_profile)},
        "options": {"return_meta": True},
    }


def parse_server_timing(value: str | None) -> dict[str, float | None]:
    result: dict[str, float | None] = {"forward_ms": None, "total_ms": None}
    if not value:
        return result
    for item in value.split(","):
        parts = [part.strip() for part in item.split(";")]
        if len(parts) != 2 or not parts[1].startswith("dur="):
            continue
        try:
            duration = float(parts[1][4:])
        except ValueError:
            continue
        if parts[0] == "forward":
            result["forward_ms"] = duration
        elif parts[0] == "total":
            result["total_ms"] = duration
    return result


def post_systemone(base_url: str, body: dict[str, Any], timeout: float = 120.0) -> tuple[int, dict[str, Any], dict[str, str]]:
    request = Request(
        base_url.rstrip("/") + "/v1/systemone",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode("utf-8")), {
                key.lower(): value for key, value in response.headers.items()
            }
    except HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = {"error": {"code": "http_error", "message": raw}}
        return exc.code, payload, {key.lower(): value for key, value in exc.headers.items()}


def infer_one_http(
    case_id: str,
    case: dict[str, Any],
    base_url: str,
    view: str,
    timeout: float = 120.0,
    question_profile: str = "custom",
) -> dict[str, Any]:
    body = systemone_body(case, view, question_profile)
    started = time.perf_counter()
    try:
        status, payload, headers = post_systemone(base_url, body, timeout=timeout)
        client_latency_ms = (time.perf_counter() - started) * 1000.0
        timing = parse_server_timing(headers.get("server-timing"))
        answer = (payload.get("answers") or {}).get("complexity") or {}
        usage = payload.get("usage") or {}
        meta = payload.get("meta") or {}
        if status != 200:
            error = payload.get("error") or {}
            answer = {"error": error.get("question_error") or error.get("code") or f"http_{status}"}
        record = parse_answer(
            case_id,
            answer,
            latency_ms=timing["total_ms"] if timing["total_ms"] is not None else client_latency_ms,
            input_tokens=int(usage.get("input_tokens") or 0),
            confidence_definition="choice_margin_normalized",
        )
        record.update({
            "http_status": status,
            "client_latency_ms": client_latency_ms,
            "server_forward_ms": timing["forward_ms"],
            "server_total_ms": timing["total_ms"],
            "model_sha256": meta.get("model_sha256"),
            "manifest_sha256": meta.get("manifest_sha256"),
            "model_id": meta.get("model_id") or payload.get("model"),
            "model_id_sources": {"payload": payload.get("model"), "meta": meta.get("model_id")},
            "runtime_meta": meta,
            "prompt_hash": canonical_hash(body),
            "input_view": view,
            "revision": meta.get("revision"),
            "question_profile": question_profile,
        })
        if status in (503, 504):
            record["status"] = "timeout" if status == 504 else "unavailable"
        elif status != 200:
            record["status"] = "error"
        if model_id_sources_conflict(record["model_id_sources"]):
            mark_identity_mismatch(record, ["model_id"])
        return record
    except Exception as exc:
        latency_ms = (time.perf_counter() - started) * 1000.0
        record = parse_answer(
            case_id, {"error": f"{type(exc).__name__}: {exc}"}, latency_ms=latency_ms, input_tokens=0,
            confidence_definition="choice_margin_normalized",
        )
        record["status"] = "timeout" if isinstance(exc, (TimeoutError, URLError)) else "error"
        record["model_id"] = None
        record["revision"] = None
        record["model_sha256"] = None
        record["manifest_sha256"] = None
        record["prompt_hash"] = canonical_hash(body)
        record["input_view"] = view
        record["question_profile"] = question_profile
        return record


def ensure_hardlink_view(source: Path, destination: Path, revision: str) -> Path:
    marker = destination.with_name(destination.name + ".source.json")
    if destination.exists():
        if marker.exists() and json.loads(marker.read_text(encoding="utf-8")).get("revision") == revision:
            return destination
        raise FileExistsError(f"model view already exists with unknown provenance: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=destination.name + "-", dir=destination.parent))
    try:
        for path in sorted(source.rglob("*")):
            if not path.is_file():
                continue
            target = staging / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(path.resolve(strict=True), target)
            except OSError:
                shutil.copyfile(path, target)
        staging.replace(destination)
        marker.write_text(json.dumps({"source": str(source), "revision": revision}, indent=2), encoding="utf-8")
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return destination


def kai_view_path(revision: str) -> Path:
    return ROOT / "models" / f"Decision-2.0-Kai-0.6B-{revision[:12]}"


def verified_kai_view() -> Path | None:
    """Reuse the pinned project copy without requiring its original Hub snapshot."""
    view = kai_view_path(MODEL_REVISION)
    if not view.exists():
        return None
    marker = view.with_name(view.name + ".source.json")
    if not marker.is_file() or json.loads(marker.read_text(encoding="utf-8")).get("revision") != MODEL_REVISION:
        raise ValueError(f"Unexpected Kai model revision or missing source marker: {view}")
    manifest = view / "MODEL_MANIFEST.json"
    if sha256_file(manifest) != EXPECTED_MANIFEST_SHA256:
        raise ValueError(f"Unexpected Kai manifest: {manifest}")
    files = json.loads(manifest.read_text(encoding="utf-8"))["files_sha256"]
    for name, digest in files.items():
        path = view / name
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"Missing or corrupt Kai file: {path}")
    return view.resolve(strict=True)



def resolve_model_path(model_path: Path | None, repo_id: str, revision: str, local_files_only: bool) -> Path:
    if model_path is not None:
        return model_path.resolve(strict=True)
    if repo_id == MODEL_ID and revision == MODEL_REVISION:
        view = verified_kai_view()
        if view is not None:
            return view

    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id, revision=revision, local_files_only=local_files_only)).resolve(strict=True)


def portable_kai_fingerprint(identity: dict[str, Any]) -> dict[str, Any]:
    # The pinned package hashes str(relative_path), but publishes POSIX names.
    # Keep every digest computed by the package and rehash the normalized map.
    files = identity["files_sha256"]
    portable = {name.replace("\\", "/"): digest for name, digest in files.items()}
    if len(portable) != len(files):
        raise ValueError("Duplicate Kai fingerprint paths")
    digest = canonical_hash(portable)
    if digest != EXPECTED_MODEL_SHA256:
        raise ValueError("Kai checkpoint does not match the pinned model")
    return {**identity, "files_sha256": portable, "model_sha256": digest}



def load_model(path: Path, device: str, threads: int) -> tuple[Any, float]:
    started = time.perf_counter()
    sys.path.insert(0, str(path))
    from decision2 import Decision2

    options = dict(device=device, threads=threads, graphs=False, kernels=False)
    if sys.platform == "win32" and sha256_file(path / "MODEL_MANIFEST.json") == EXPECTED_MANIFEST_SHA256:
        from decision2._vendor.dev2model import infer

        original = infer.checkpoint_fingerprint

        def windows_fingerprint(*args: Any, **kwargs: Any) -> dict[str, Any]:
            return portable_kai_fingerprint(original(*args, **kwargs))

        infer.checkpoint_fingerprint = windows_fingerprint
        try:
            model = Decision2.from_pretrained(path, **options)
        finally:
            infer.checkpoint_fingerprint = original
    else:
        model = Decision2.from_pretrained(path, **options)
    return model, (time.perf_counter() - started) * 1000.0


def process_metrics() -> dict[str, Any]:
    import psutil

    process = psutil.Process()
    memory = process.memory_info()
    cpu = process.cpu_times()
    return {
        "rss_bytes": memory.rss,
        "cpu_user_seconds": cpu.user,
        "cpu_system_seconds": cpu.system,
        "threads": process.num_threads(),
    }


def peak_working_set_bytes() -> int | None:
    if os.name != "nt":
        try:
            import resource

            value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return int(value * 1024) if sys.platform != "darwin" else int(value)
        except (ImportError, AttributeError):
            return None
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        handle = kernel32.GetCurrentProcess()
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return None
        return int(counters.PeakWorkingSetSize)
    except Exception:
        return None


def gpu_metrics(device: str) -> dict[str, Any]:
    if not device.startswith("cuda"):
        return {"used": False, "allocated_bytes": None, "reserved_bytes": None, "peak_allocated_bytes": None, "peak_reserved_bytes": None}
    import torch

    return {
        "used": torch.cuda.is_available(),
        "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "allocated_bytes": torch.cuda.memory_allocated(0) if torch.cuda.is_available() else None,
        "reserved_bytes": torch.cuda.memory_reserved(0) if torch.cuda.is_available() else None,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(0) if torch.cuda.is_available() else None,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(0) if torch.cuda.is_available() else None,
    }


def hardware_metadata() -> dict[str, Any]:
    import psutil

    memory = psutil.virtual_memory()
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "logical_cpu_count": os.cpu_count(),
        "total_memory_bytes": memory.total,
    }


def infer_one(
    model: Any,
    case: dict[str, Any],
    view: str,
    question_profile: str = "custom",
) -> tuple[dict[str, Any], dict[str, Any]]:
    state = state_for_case(case, view)
    question = complexity_question(question_profile)
    started = time.perf_counter()
    metrics_before = process_metrics()
    try:
        result = model.system_one(state=state, questions={"complexity": question})
        latency_ms = (time.perf_counter() - started) * 1000.0
        answer = result.get("answers", {}).get("complexity") or {}
        usage = result.get("usage") or {}
        record = parse_answer(
            case["id"], answer, latency_ms=latency_ms, input_tokens=int(usage.get("input_tokens") or 0)
        )
    except Exception as exc:
        latency_ms = (time.perf_counter() - started) * 1000.0
        record = parse_answer(
            case["id"], {"error": f"{type(exc).__name__}: {exc}"}, latency_ms=latency_ms, input_tokens=0
        )
        record["status"] = "timeout" if isinstance(exc, TimeoutError) else "error"
    metrics_after = process_metrics()
    record["prompt_hash"] = canonical_hash({"state": state, "questions": {"complexity": question}})
    record["input_view"] = view
    record["question_profile"] = question_profile
    record["rss_bytes"] = metrics_after["rss_bytes"]
    record["cpu_seconds"] = (
        metrics_after["cpu_user_seconds"] - metrics_before["cpu_user_seconds"]
        + metrics_after["cpu_system_seconds"] - metrics_before["cpu_system_seconds"]
    )
    return record, result if "result" in locals() else {}


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def latency_summary(values: list[float]) -> dict[str, Any]:
    return {
        "count": len(values),
        "mean_ms": sum(values) / len(values) if values else None,
        "p50_ms": percentile(values, 0.50),
        "p95_ms": percentile(values, 0.95),
        "p99_ms": percentile(values, 0.99) if len(values) >= 20 else None,
        "p99_note": None if len(values) >= 20 else "insufficient samples; fewer than 20",
    }


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def non_negative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be greater than or equal to zero")
    return parsed


def warmup_count(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if not 0 <= parsed <= len(WARMUP_STATES):
        raise argparse.ArgumentTypeError(f"must be between 0 and {len(WARMUP_STATES)}")
    return parsed


def validate_run_options(args: argparse.Namespace) -> None:
    profile_name, profile = profile_for_args(args)
    if getattr(args, "runtime", None) == "direct" and not profile["supports_direct"]:
        raise ValueError(f"{profile_name.title()} model profile supports only native srun runtime; direct mode is out of scope")
    if not isinstance(args.performance_repeats, int) or isinstance(args.performance_repeats, bool) or args.performance_repeats <= 0:
        raise ValueError("performance_repeats must be an integer greater than zero")
    if not isinstance(args.warmup, int) or isinstance(args.warmup, bool) or not 0 <= args.warmup <= len(WARMUP_STATES):
        raise ValueError(f"warmup must be an integer between 0 and {len(WARMUP_STATES)}")
    repeat_index = getattr(args, "repeat_index", None)
    if repeat_index is not None:
        if not isinstance(repeat_index, int) or isinstance(repeat_index, bool) or repeat_index < 0:
            raise ValueError("repeat_index must be an integer greater than or equal to zero")
        if args.performance_repeats != 1:
            raise ValueError("repeat_index requires performance_repeats=1")


def identity_equal(field: str, observed: Any, expected: Any) -> bool:
    if field == "model_id" and isinstance(observed, str) and isinstance(expected, str):
        return observed == expected or ("/" not in observed and observed == expected.rsplit("/", 1)[-1])
    return observed == expected


def model_id_sources_conflict(sources: dict[str, Any]) -> bool:
    payload_model = sources.get("payload")
    meta_model = sources.get("meta")
    if payload_model in (None, "") or meta_model in (None, ""):
        return False
    return not (
        identity_equal("model_id", payload_model, meta_model)
        or identity_equal("model_id", meta_model, payload_model)
    )


def mark_identity_mismatch(record: dict[str, Any], fields: list[str]) -> None:
    if record.get("status") != "ok":
        return
    record["status"] = "identity_mismatch"
    record["difficulty"] = None
    record["confidence"] = None
    record["probabilities"] = None
    record["error"] = "model identity mismatch: " + ", ".join(sorted(fields))


def validate_identity(
    record: dict[str, Any], expected: dict[str, Any], observed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if observed is None:
        runtime_meta = record.get("runtime_meta") or {}
        observed = {
            field: runtime_meta[field] if field in runtime_meta else record.get(field)
            for field in expected
        }
    conflicts = {
        field: {"expected": expected_value, "observed": observed[field]}
        for field, expected_value in expected.items()
        if expected_value is not None and observed[field] not in (None, "")
        and not identity_equal(field, observed[field], expected_value)
    }
    model_id_sources = record.get("model_id_sources") or {}
    if model_id_sources_conflict(model_id_sources):
        conflicts["model_id"] = {
            "expected": expected.get("model_id"),
            "observed": observed.get("model_id"),
            "sources": model_id_sources,
        }
    missing_fields = sorted(
        field for field in expected
        if observed.get(field) in (None, "") and field not in conflicts
    )
    result = {
        "status": "conflict" if conflicts else "missing" if missing_fields else "matched",
        "missing_fields": missing_fields,
        "conflicts": conflicts,
    }
    record["expected_model_identity"] = expected
    record["observed_model_identity"] = observed
    record["identity_validation"] = result
    if conflicts and record.get("status") == "ok":
        mark_identity_mismatch(record, sorted(conflicts))
    return result


def identity_summary(validations: list[dict[str, Any]]) -> dict[str, Any]:
    missing_fields = sorted({field for item in validations for field in item["missing_fields"]})
    conflict_counts: dict[str, int] = {}
    for item in validations:
        for field in item["conflicts"]:
            conflict_counts[field] = conflict_counts.get(field, 0) + 1
    return {
        "status": "conflict" if conflict_counts else "missing" if missing_fields else "matched",
        "missing_fields": missing_fields,
        "conflicts": conflict_counts,
    }


def observed_identities(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    identities = []
    seen = set()
    for record in records:
        identity = record.get("observed_model_identity")
        if identity is None:
            continue
        key = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if key not in seen:
            seen.add(key)
            identities.append(identity)
    return identities


def attempt_summary(case_attempts: list[list[dict[str, Any]]], repeats: int) -> dict[str, Any]:
    records = [record for attempts in case_attempts for record in attempts]
    total_cases = len(case_attempts)
    successful_cases = sum(bool(attempts) and attempts[0]["status"] == "ok" for attempts in case_attempts)
    successful_attempts = sum(record["status"] == "ok" for record in records)
    total_attempts = len(records)
    failed_attempts = total_attempts - successful_attempts
    expected_technical_attempts = total_cases * repeats
    return {
        "status": "completed" if total_attempts == expected_technical_attempts and failed_attempts == 0 else "completed_with_failures",
        "total_cases": total_cases,
        "successful_cases": successful_cases,
        "total_attempts": total_attempts,
        "successful_attempts": successful_attempts,
        "failed_attempts": failed_attempts,
        "expected_technical_attempts": expected_technical_attempts,
    }


def run_direct(args: argparse.Namespace, run_id: str) -> dict[str, Any]:
    validate_run_options(args)
    profile_name, profile = profile_for_args(args)
    repeat_offset = repeat_index_for_args(args)
    cases = load_cases(args.dataset, args.split)
    if not cases:
        raise ValueError(f"no cases found for split {args.split!r}")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    source = resolve_model_path(args.model_path, args.repo_id, args.revision, args.local_files_only)
    has_links = any(path.is_symlink() for path in source.rglob("*"))
    if has_links:
        view = kai_view_path(args.revision)
        source = ensure_hardlink_view(source, view, args.revision)
    model, load_ms = load_model(source, args.device, args.threads)
    manifest = model.manifest
    manifest_identity = manifest.get("identity") or {}
    observed_model_identity = {
        field: manifest.get(field)
        for field in ("model_id", "revision", "model_sha256", "manifest_sha256")
    }
    observed_model_identity.update({
        field: manifest_identity.get(field)
        for field in ("model_id", "revision", "model_sha256", "manifest_sha256")
        if manifest_identity.get(field) not in (None, "")
    })
    observed_model_identity["model_id"] = (
        observed_model_identity.get("model_id") or manifest.get("repo_id")
    )
    expected_model_identity = {"model_id": args.repo_id, "revision": args.revision}
    if args.repo_id == profile["model_id"] and args.revision == profile["revision"]:
        expected_model_identity.update({
            field: value
            for field, value in identity_for_profile(profile).items()
            if field not in ("model_id", "revision")
        })
    warmup_latencies: list[float] = []
    first_inference_ms = None
    for state in WARMUP_STATES[: args.warmup]:
        started = time.perf_counter()
        model.system_one(state=state, questions={"complexity": complexity_question(args.question_profile)})
        latency = (time.perf_counter() - started) * 1000.0
        if first_inference_ms is None:
            first_inference_ms = latency
        warmup_latencies.append(latency)
    decisions_path = args.output_dir / "decisions.jsonl"
    latency_path = args.output_dir / "latency-samples.jsonl"
    successful_latencies: list[float] = []
    failure_latencies: list[float] = []
    statuses: dict[str, int] = {}
    case_attempts: list[list[dict[str, Any]]] = []
    identity_validations: list[dict[str, Any]] = []
    with decisions_path.open("w", encoding="utf-8") as decision_handle, latency_path.open("w", encoding="utf-8") as latency_handle:
        for case in cases:
            first_record = None
            attempts: list[dict[str, Any]] = []
            for technical_index in range(args.performance_repeats):
                record, _ = infer_one(model, case, args.input_view, args.question_profile)
                record.update({
                    "run_id": run_id,
                    "repeat_index": repeat_offset + technical_index,
                    "model_id": observed_model_identity.get("model_id"),
                    "revision": observed_model_identity.get("revision"),
                    "model_sha256": observed_model_identity.get("model_sha256"),
                    "manifest_sha256": observed_model_identity.get("manifest_sha256"),
                    "tokenizer_sha256": manifest.get("files_sha256", {}).get("tokenizer.json"),
                    "preprocess_hash": sha256_file(Path(__file__)),
                    "device": args.device,
                    "threads": args.threads,
                })
                identity_validations.append(validate_identity(record, expected_model_identity, observed_model_identity))
                statuses[record["status"]] = statuses.get(record["status"], 0) + 1
                if record["status"] == "ok":
                    successful_latencies.append(record["latency_ms"])
                else:
                    failure_latencies.append(record["latency_ms"])
                latency_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                if first_record is None:
                    first_record = record
                attempts.append(record)
            case_attempts.append(attempts)
            decision_handle.write(json.dumps(first_record, ensure_ascii=False) + "\n")
            decision_handle.flush()
            latency_handle.flush()
    metadata = {
        **attempt_summary(case_attempts, args.performance_repeats),
        "run_id": run_id,
        "model_profile": profile_name,
        "model_family": profile["family"],
        "native_files": profile["native_files"],
        "repeat_index": repeat_offset,
        "git_sha": git_sha(),
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": sha256_file(args.dataset),
        "split": args.split,
        "case_count": len(cases),
        "expected_model_identity": expected_model_identity,
        "observed_model_identity": observed_model_identity,
        "observed_model_identities": observed_identities([
            record for attempts in case_attempts for record in attempts
        ]),
        "identity_validation": identity_summary(identity_validations),
        "model_id": args.repo_id,
        "model_revision": args.revision,
        "model_path": str(source),
        "model_sha256": manifest.get("identity", {}).get("model_sha256"),
        "model_name": manifest.get("model_name"),
        "parameter_count": manifest.get("parameters", {}).get("loaded"),
        "runtime": "decision2.Decision2.from_pretrained",
        "trust_remote_code": False,
        "device": args.device,
        "threads": args.threads,
        "input_view": args.input_view,
        "question_profile": args.question_profile,
        "prompt_hash": canonical_hash({"question": complexity_question(args.question_profile)}),
        "class_order": CLASS_ORDER,
        "warmup_requests": len(warmup_latencies),
        "performance_repeats": args.performance_repeats,
        "seed": args.seed,
        "model_load_ms": load_ms,
        "first_inference_ms": first_inference_ms,
        "warmup_latency": latency_summary(warmup_latencies),
        "inference_latency": latency_summary(successful_latencies),
        "failure_latency": latency_summary(failure_latencies),
        "statuses": statuses,
        "hardware": hardware_metadata(),
        "process": process_metrics(),
        "peak_working_set_bytes": peak_working_set_bytes(),
        "gpu": gpu_metrics(args.device),
        "versions": runtime_versions(),
        "decisions_sha256": sha256_file(decisions_path),
        "latency_samples_sha256": sha256_file(latency_path),
        "router_end_to_end_extra_latency_ms": None,
        "router_end_to_end_note": "not measured by independent Python inference runner",
    }
    (args.output_dir / f"{profile_name}-run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata


def get_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    with urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def served_model_card(base_url: str, model_profile: str = "kai") -> dict[str, Any]:
    profile = get_model_profile(model_profile)
    payload = get_json(base_url.rstrip("/") + "/v1/models")
    cards = payload.get("data") or []
    if len(cards) != 1:
        raise ValueError(f"expected exactly one served model, got {len(cards)}")
    card = cards[0]
    if card.get("model_sha256") != profile["model_sha256"]:
        raise ValueError(f"unexpected served model identity: {card.get('model_sha256')!r}")
    if not profile["supports_direct"] and card.get("revision") != profile["revision"]:
        raise ValueError(f"unexpected served model revision: {card.get('revision')!r}")
    if card.get("ready") is not True:
        raise ValueError(f"served model is not ready: {card.get('status')!r}")
    return card


def docker_stats(container: str | None) -> dict[str, Any] | None:
    if not container:
        return None
    result = subprocess.run(
        ["docker", "stats", "--no-stream", "--format", "{{.CPUPerc}}|{{.MemUsage}}|{{.MemPerc}}|{{.NetIO}}|{{.BlockIO}}", container],
        capture_output=True, text=True, timeout=15,
    )
    return {"raw": result.stdout.strip(), "exit_code": result.returncode} if result.returncode == 0 else None


def container_peak_memory(container: str | None) -> int | None:
    if not container:
        return None
    result = subprocess.run(
        ["docker", "exec", container, "cat", "/sys/fs/cgroup/memory.peak"],
        capture_output=True, text=True, timeout=15,
    )
    if result.returncode != 0:
        return None
    try:
        return int(result.stdout.strip())
    except ValueError:
        return None


def run_srun(args: argparse.Namespace, run_id: str) -> dict[str, Any]:
    validate_run_options(args)
    profile_name, profile = profile_for_args(args)
    repeat_offset = repeat_index_for_args(args)
    cases = load_cases(args.dataset, args.split)
    if not cases:
        raise ValueError(f"no cases found for split {args.split!r}")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    card = served_model_card(args.base_url, profile_name)
    expected_model_identity = identity_for_profile(profile)
    observed_model_identity = {
        "model_id": card.get("id"),
        "revision": card.get("revision"),
        "model_sha256": card.get("model_sha256"),
        "manifest_sha256": card.get("manifest_sha256"),
    }
    startup_validation = validate_identity({"status": "ok", **observed_model_identity}, expected_model_identity, observed_model_identity)
    if startup_validation["conflicts"]:
        raise ValueError(f"unexpected served model identity: {startup_validation['conflicts']}")
    identity_validations = [startup_validation]
    warmup_latencies: list[float] = []
    first_inference_ms = None
    for index, state in enumerate(WARMUP_STATES[: args.warmup]):
        record = infer_one_http(
            f"warmup-{index}", {"messages": [{"role": "user", "content": state}], "tools": []},
            args.base_url, args.input_view, question_profile=args.question_profile,
        )
        identity_validations.append(validate_identity(record, expected_model_identity))
        if record["status"] != "ok":
            raise RuntimeError(f"warmup failed: {record.get('error')}")
        if first_inference_ms is None:
            first_inference_ms = record["latency_ms"]
        warmup_latencies.append(record["latency_ms"])
    decisions_path = args.output_dir / "decisions.jsonl"
    latency_path = args.output_dir / "latency-samples.jsonl"
    successful_latencies: list[float] = []
    failure_latencies: list[float] = []
    statuses: dict[str, int] = {}
    case_attempts: list[list[dict[str, Any]]] = []
    with decisions_path.open("w", encoding="utf-8") as decision_handle, latency_path.open("w", encoding="utf-8") as latency_handle:
        for case in cases:
            first_record = None
            attempts: list[dict[str, Any]] = []
            for technical_index in range(args.performance_repeats):
                record = infer_one_http(
                    case["id"], case, args.base_url, args.input_view, question_profile=args.question_profile
                )
                record.update({
                    "run_id": run_id,
                    "repeat_index": repeat_offset + technical_index,
                    "preprocess_hash": sha256_file(Path(__file__)),
                    "device": "cpu",
                    "threads": args.threads,
                })
                identity_validations.append(validate_identity(record, expected_model_identity))
                statuses[record["status"]] = statuses.get(record["status"], 0) + 1
                if record["status"] == "ok":
                    successful_latencies.append(record["latency_ms"])
                else:
                    failure_latencies.append(record["latency_ms"])
                latency_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                if first_record is None:
                    first_record = record
                attempts.append(record)
            case_attempts.append(attempts)
            decision_handle.write(json.dumps(first_record, ensure_ascii=False) + "\n")
            decision_handle.flush()
            latency_handle.flush()
    metadata = {
        **attempt_summary(case_attempts, args.performance_repeats),
        "run_id": run_id,
        "model_profile": profile_name,
        "model_family": profile["family"],
        "native_files": profile["native_files"],
        "repeat_index": repeat_offset,
        "git_sha": git_sha(),
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": sha256_file(args.dataset),
        "split": args.split,
        "case_count": len(cases),
        "expected_model_identity": expected_model_identity,
        "observed_model_identity": case_attempts[0][0]["observed_model_identity"],
        "observed_model_identities": observed_identities([
            record for attempts in case_attempts for record in attempts
        ]),
        "startup_model_identity": observed_model_identity,
        "identity_validation": identity_summary(identity_validations),
        "model_id": profile["model_id"],
        "model_revision": profile["revision"],
        "model_sha256": card["model_sha256"],
        "model_name": card["id"],
        "parameter_count": card.get("parameters") or profile.get("parameters"),
        "runtime": "vllm-srun 0.2.0 HTTP /v1/systemone",
        "runtime_container": args.runtime_container,
        "runtime_image": "ghcr.io/vllm-project/semantic-router/vllm-sr:v0.5.0",
        "base_url": args.base_url,
        "trust_remote_code": False,
        "device": card.get("device"),
        "dtype": card.get("dtype"),
        "threads": args.threads,
        "input_view": args.input_view,
        "question_profile": args.question_profile,
        "prompt_hash": canonical_hash({"question": complexity_question(args.question_profile)}),
        "class_order": CLASS_ORDER,
        "warmup_requests": len(warmup_latencies),
        "performance_repeats": args.performance_repeats,
        "seed": args.seed,
        "model_load_ms": args.model_load_ms,
        "model_load_note": "measured from container start to /health ready; supplied by operator",
        "first_inference_ms": first_inference_ms,
        "warmup_latency": latency_summary(warmup_latencies),
        "inference_latency": latency_summary(successful_latencies),
        "failure_latency": latency_summary(failure_latencies),
        "statuses": statuses,
        "hardware": hardware_metadata(),
        "runtime_process": docker_stats(args.runtime_container),
        "peak_working_set_bytes": container_peak_memory(args.runtime_container),
        "gpu": {"used": False, "note": "CPU runtime; no GPU memory allocated"},
        "model_card": card,
        "versions": runtime_versions(),
        "decisions_sha256": sha256_file(decisions_path),
        "latency_samples_sha256": sha256_file(latency_path),
        "router_end_to_end_extra_latency_ms": None,
        "router_end_to_end_note": "not measured by standalone vllm-srun HTTP runner",
    }
    (args.output_dir / f"{profile_name}-run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata


def run(args: argparse.Namespace, run_id: str) -> dict[str, Any]:
    if args.runtime == "srun":
        return run_srun(args, run_id)
    return run_direct(args, run_id)


def runtime_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {}
    for name in ("torch", "transformers", "huggingface_hub", "peft", "accelerate", "psutil"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", None)
        except Exception:
            versions[name] = None
    return versions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run real semantic decision models for semantic-routing evaluation")
    parser.add_argument("--runtime", choices=["srun", "direct"], default="srun")
    parser.add_argument("--model-profile", choices=sorted(MODEL_PROFILES), default="kai")
    parser.add_argument("--base-url", default="http://127.0.0.1:18100")
    parser.add_argument("--runtime-container", default="step-router-kai-cd49ea3813fd")
    parser.add_argument("--model-load-ms", type=float)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["all", "development", "test"], default="all")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--repo-id")
    parser.add_argument("--revision")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--input-view", choices=["current-user", "request-json"], default="current-user")
    parser.add_argument("--question-profile", choices=["custom", "upstream-canonical"], default="upstream-canonical")
    parser.add_argument("--warmup", type=warmup_count, default=3)
    parser.add_argument("--performance-repeats", type=positive_int, default=1)
    parser.add_argument("--repeat-index", type=non_negative_int)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    profile = get_model_profile(args.model_profile)
    args.repo_id = args.repo_id or profile["model_id"]
    args.revision = args.revision or profile["revision"]
    validate_run_options(args)
    cases = load_cases(args.dataset, args.split)
    if args.dry_run:
        print(json.dumps({
            "status": "dry_run",
            "dataset_sha256": sha256_file(args.dataset),
            "split": args.split,
            "model_profile": args.model_profile,
            "model_id": args.repo_id,
            "revision": args.revision,
            "repeat_index": args.repeat_index,
            "input_view": args.input_view,
            "question_profile": args.question_profile,
            "runtime": args.runtime,
            "base_url": args.base_url if args.runtime == "srun" else None,
            "requests": [{"id": case["id"], "state": state_for_case(case, args.input_view)} for case in cases],
        }, ensure_ascii=False, indent=2))
        return 0
    run_id = args.run_id or uuid.uuid4().hex
    metadata = run(args, run_id)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0 if metadata["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
