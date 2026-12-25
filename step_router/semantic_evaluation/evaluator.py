"""Dataset loading, evaluation orchestration, and deterministic artifacts."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .metrics import build_comparisons, compute_metrics
from .routing import (
    DIFFICULTIES,
    HYBRID_MODES,
    MODELS,
    STRATEGIES,
    EvaluationError,
    is_number,
    route_case,
    validate_threshold,
)

SPLITS = ("all", "development", "test")
ARTIFACTS = (
    "run.json", "predictions.jsonl", "metrics.json", "comparison.csv",
    "confusion_matrix.csv", "latency.csv", "analysis.md",
)
CASE_FIELDS = (
    "id", "family_id", "language", "category", "messages", "tools", "difficulty",
    "preferred_model", "acceptable_models", "requires_history", "active_tool_loop",
    "label_confidence", "rationale", "source", "split", "tags", "explicit_model",
)


def _require(mapping: Any, key: str, context: str) -> Any:
    if not isinstance(mapping, dict) or key not in mapping:
        raise EvaluationError(f"{context}: missing required field {key!r}")
    return mapping[key]


def _nonempty_string(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EvaluationError(f"{context}: expected a non-empty string")
    return value


def validate_dataset(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise EvaluationError("dataset must be a JSON object")
    schema_version = _require(value, "schema_version", "dataset")
    if isinstance(schema_version, bool) or not (
        isinstance(schema_version, str) and schema_version.strip()
        or isinstance(schema_version, int) and schema_version > 0
    ):
        raise EvaluationError("dataset.schema_version must be a non-empty string or positive integer")
    for key in ("dataset_version", "source"):
        _nonempty_string(_require(value, key, "dataset"), f"dataset.{key}")
    seed = _require(value, "seed", "dataset")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise EvaluationError("dataset.seed must be an integer")
    cases = _require(value, "cases", "dataset")
    if not isinstance(cases, list):
        raise EvaluationError("dataset.cases must be a list")

    ids: set[str] = set()
    family_splits: dict[str, str] = {}
    for index, case in enumerate(cases):
        context = f"dataset.cases[{index}]"
        if not isinstance(case, dict):
            raise EvaluationError(f"{context}: expected an object")
        for key in CASE_FIELDS:
            _require(case, key, context)
        case_id = _nonempty_string(case["id"], f"{context}.id")
        if case_id in ids:
            raise EvaluationError(f"duplicate case id: {case_id}")
        ids.add(case_id)
        family_id = _nonempty_string(case["family_id"], f"{context}.family_id")
        split = case["split"]
        if split not in ("development", "test"):
            raise EvaluationError(f"{context}.split must be development or test")
        previous = family_splits.setdefault(family_id, split)
        if previous != split:
            raise EvaluationError(f"family {family_id!r} appears in both development and test splits")
        if case["language"] not in ("zh", "en", "mixed"):
            raise EvaluationError(f"{context}.language must be zh, en, or mixed")
        _nonempty_string(case["category"], f"{context}.category")
        if not isinstance(case["messages"], list):
            raise EvaluationError(f"{context}.messages must be a list")
        if not isinstance(case["tools"], list):
            raise EvaluationError(f"{context}.tools must be a list")
        if case["difficulty"] not in DIFFICULTIES:
            raise EvaluationError(f"{context}.difficulty is invalid")
        if case["preferred_model"] not in MODELS:
            raise EvaluationError(f"{context}.preferred_model is invalid")
        acceptable = case["acceptable_models"]
        if (not isinstance(acceptable, list) or not acceptable
                or any(model not in MODELS for model in acceptable)
                or len(set(acceptable)) != len(acceptable)):
            raise EvaluationError(f"{context}.acceptable_models must contain unique valid models")
        if case["preferred_model"] not in acceptable:
            raise EvaluationError(f"{context}.preferred_model must be acceptable")
        for key in ("requires_history", "active_tool_loop"):
            if not isinstance(case[key], bool):
                raise EvaluationError(f"{context}.{key} must be boolean")
        confidence = case["label_confidence"]
        numeric_confidence = is_number(confidence) and 0 <= float(confidence) <= 1
        categorical_confidence = (
            isinstance(confidence, str) and confidence.strip().lower() in {"low", "medium", "high"}
        )
        if not numeric_confidence and not categorical_confidence:
            raise EvaluationError(
                f"{context}.label_confidence must be in [0, 1] or low/medium/high"
            )
        _nonempty_string(case["rationale"], f"{context}.rationale")
        _nonempty_string(case["source"], f"{context}.source")
        if not isinstance(case["tags"], list) or any(not isinstance(tag, str) for tag in case["tags"]):
            raise EvaluationError(f"{context}.tags must be a list of strings")
        if case["explicit_model"] is not None and case["explicit_model"] not in MODELS:
            raise EvaluationError(f"{context}.explicit_model is invalid")
    return value


def load_dataset(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise EvaluationError(f"cannot read dataset {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise EvaluationError(f"invalid dataset JSON {path}: {exc}") from exc
    return validate_dataset(value)


def select_cases(dataset: dict[str, Any], split: str) -> list[dict[str, Any]]:
    if split not in SPLITS:
        raise EvaluationError(f"invalid split: {split}")
    validate_dataset(dataset)
    if split == "all":
        return list(dataset["cases"])
    return [case for case in dataset["cases"] if case["split"] == split]


def file_hash(path: str | Path | None) -> str | None:
    if path is None:
        return None
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: str | Path, kind: str) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    path = Path(path)
    records: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise EvaluationError(f"cannot read {kind} JSONL {path}: {exc}") from exc
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            failures.append({"input": kind, "line": line_number, "reason": f"invalid_json: {exc.msg}"})
            continue
        if not isinstance(record, dict) or not isinstance(record.get("id"), str) or not record["id"]:
            failures.append({"input": kind, "line": line_number, "reason": "missing_or_invalid_id"})
            continue
        if record["id"] in records:
            failures.append({"input": kind, "line": line_number, "id": record["id"], "reason": "duplicate_id"})
            continue
        records[record["id"]] = record
    return records, failures


def _index_observations(
    observations: list[dict[str, Any]] | dict[str, dict[str, Any]] | None,
    kind: str,
    case_ids: set[str],
    failures: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    if observations is None:
        return {}
    if isinstance(observations, dict):
        records = dict(observations)
    else:
        records = {}
        for index, record in enumerate(observations):
            if not isinstance(record, dict) or not isinstance(record.get("id"), str) or not record["id"]:
                failures.append({"input": kind, "index": index, "reason": "missing_or_invalid_id"})
                continue
            if record["id"] in records:
                failures.append({"input": kind, "index": index, "id": record["id"], "reason": "duplicate_id"})
                continue
            records[record["id"]] = record
    for case_id in sorted(set(records) - case_ids):
        failures.append({"input": kind, "id": case_id, "reason": "unknown_case_id"})
    return records


def evaluate(
    dataset: dict[str, Any],
    *,
    decisions: list[dict[str, Any]] | dict[str, dict[str, Any]] | None = None,
    r2_results: list[dict[str, Any]] | dict[str, dict[str, Any]] | None = None,
    strategies: list[str] | tuple[str, ...] = STRATEGIES,
    hybrid_mode: str = "protect_only",
    confidence_threshold: float = 0.8,
    seed: int = 0,
    include_comparisons: bool = True,
) -> dict[str, Any]:
    validate_dataset(dataset)
    if hybrid_mode not in HYBRID_MODES:
        raise EvaluationError(f"unknown hybrid mode: {hybrid_mode}")
    threshold = validate_threshold(confidence_threshold)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise EvaluationError("seed must be an integer")
    requested = list(strategies)
    if any(strategy not in STRATEGIES for strategy in requested):
        raise EvaluationError("strategies contains an unknown strategy")
    selected_strategies = [strategy for strategy in STRATEGIES if strategy in requested]

    cases = list(dataset["cases"])
    case_ids = {case["id"] for case in cases}
    input_failures: list[dict[str, Any]] = []
    decision_records = _index_observations(decisions, "decisions", case_ids, input_failures)
    native_records = _index_observations(r2_results, "r2_results", case_ids, input_failures)
    predictions = [
        route_case(
            case,
            strategy,
            decision=decision_records.get(case["id"]),
            native=native_records.get(case["id"]),
            hybrid_mode=hybrid_mode,
            confidence_threshold=threshold,
        )
        for strategy in selected_strategies
        for case in cases
    ]
    metrics = compute_metrics(cases, predictions, selected_strategies)
    comparisons = build_comparisons(cases, predictions, selected_strategies) if include_comparisons else []
    return {
        "predictions": predictions,
        "metrics": metrics,
        "comparisons": comparisons,
        "input_failures": input_failures,
        "missing_records": {
            "decisions": sorted(case_ids - set(decision_records)),
            "r2_results": sorted(case_ids - set(native_records)),
        },
    }


def _git_sha() -> str | None:
    root = Path(__file__).resolve().parents[2]
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
            check=False, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() if completed.returncode == 0 and completed.stdout.strip() else None


def _runtime_versions() -> dict[str, Any]:
    try:
        yaml_version = importlib.metadata.version("PyYAML")
    except importlib.metadata.PackageNotFoundError:
        yaml_version = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pyyaml": yaml_version,
        "evaluator": "phase-4c-1",
    }


def _strategy_config(strategies: list[str], hybrid_mode: str, threshold: float) -> dict[str, Any]:
    configs = {
        "R0": {"kind": "fixed_policy", "selected_model": "step-5"},
        "R1": {"kind": "fixed_policy", "selected_model": "step-3.7-flash"},
        "R2": {"kind": "native_observation_only", "approximation": False},
        "R3": {
            "kind": "semantic_difficulty_mapping",
            "mapping": {"easy": "step-3.7-flash", "medium": "step-5", "hard": "step-5"},
            "difficulty_role": "classifier",
        },
        "R4": {
            "kind": "hybrid",
            "mode": hybrid_mode,
            "confidence_threshold": threshold,
            "protected_fields": ["explicit_model", "requires_history", "active_tool_loop"],
            "difficulty_role": "diagnostic",
        },
    }
    return {strategy: configs[strategy] for strategy in strategies}


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})


def _analysis(dataset: dict[str, Any], metrics: dict[str, Any], comparisons: list[dict[str, Any]]) -> str:
    lines = [
        "# Semantic routing evaluation",
        "",
        "This report is an **offline composition** of supplied observations and routing rules. "
        "It does not claim native-router integration or live model execution.",
        "",
        f"Dataset: `{dataset['dataset_version']}`; selected cases: {dataset['case_count']}.",
        "",
        "## Strategy summary",
        "",
        "| Strategy | ok | unavailable | timeout | error | not_executed | Preferred agreement | Acceptable |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for strategy, summary in metrics["strategies"].items():
        statuses = summary["status_counts"]
        preferred = summary["model_routing"]["preferred_agreement"]["rate"]
        acceptable = summary["model_routing"]["acceptable"]["rate"]
        lines.append(
            f"| {strategy} | {statuses['ok']} | {statuses['unavailable']} | {statuses['timeout']} | "
            f"{statuses['error']} | {statuses['not_executed']} | {preferred} | {acceptable} |"
        )

    def display(metric: dict[str, Any]) -> str:
        if metric["rate"] is None:
            return "null"
        return f"{metric['numerator']}/{metric['denominator']} ({metric['rate']})"

    lines.extend([
        "",
        "## Canonical routing metrics",
        "",
        "Rates use successfully routed cases as denominators; eligible and unrouted counts are in `metrics.json`.",
        "",
        "| Strategy | step5_preferred_to_flash_rate | unsafe_downgrade_rate | over_routing_rate | "
        "easy_over_routing_rate | both_acceptable_selection (Flash) | both_acceptable_selection (Step 5) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for strategy, summary in metrics["strategies"].items():
        routing = summary["model_routing"]
        both = routing["both_acceptable_selection"]
        lines.append(
            f"| {strategy} | {display(routing['step5_preferred_to_flash_rate'])} | "
            f"{display(routing['unsafe_downgrade_rate'])} | {display(routing['over_routing_rate'])} | "
            f"{display(routing['easy_over_routing_rate'])} | {display(both['flash'])} | {display(both['step5'])} |"
        )
    lines.extend([
        "",
        "R2 uses only supplied native-router JSONL observations; missing observations remain unavailable. "
        "R3 difficulty metrics are classifier metrics. R4 difficulty metrics are diagnostic only because "
        "protection and hybrid rules can override the semantic prediction.",
        "",
        "Latency summaries are descriptive. Repeated observations are not independent task samples. "
        "Paired confidence intervals, when present, use a normal approximation on shared case IDs.",
        "",
        "## Paired comparisons",
        "",
    ])
    if not comparisons:
        lines.append("No strategy pairs were compared.")
    for comparison in comparisons:
        lines.append(f"### {comparison['left_strategy']} vs {comparison['right_strategy']}")
        lines.append("")
        lines.append("| Metric | Paired n | Left minus right | Approximate 95% CI |")
        lines.append("|---|---:|---:|---:|")
        for metric in comparison["metrics"]:
            low = metric["ci95_low"]
            high = metric["ci95_high"]
            interval = f"[{low}, {high}]" if low is not None and high is not None else "null"
            lines.append(f"| {metric['metric']} | {metric['paired_n']} | {metric['difference']} | {interval} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _write_artifacts(
    output_dir: Path,
    run: dict[str, Any],
    result: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "run.json", run)
    with (output_dir / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in result["predictions"]:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n")
    _write_json(output_dir / "metrics.json", result["metrics"])

    comparison_rows = [
        {"left_strategy": comparison["left_strategy"],
         "right_strategy": comparison["right_strategy"], **metric}
        for comparison in result["comparisons"]
        for metric in comparison["metrics"]
    ]
    _write_csv(output_dir / "comparison.csv", [
        "left_strategy", "right_strategy", "metric", "paired_n", "left_numerator",
        "left_denominator", "right_numerator", "right_denominator", "difference",
        "ci95_low", "ci95_high", "ci_method",
    ], comparison_rows)

    confusion_rows = []
    latency_rows = []
    for strategy, summary in result["metrics"]["strategies"].items():
        difficulty = summary["difficulty"]
        if difficulty is not None:
            for actual, predicted_row in difficulty["confusion_matrix"].items():
                for predicted, count in predicted_row.items():
                    confusion_rows.append({
                        "strategy": strategy, "role": difficulty["role"], "actual": actual,
                        "predicted": predicted, "count": count,
                    })
        latency_rows.append({"strategy": strategy, **summary["latency"]})
    _write_csv(output_dir / "confusion_matrix.csv",
               ["strategy", "role", "actual", "predicted", "count"], confusion_rows)
    _write_csv(output_dir / "latency.csv", [
        "strategy", "unit", "sample_count", "task_sample_count", "family_sample_count",
        "mean", "p50", "p95", "p99", "percentile_method", "repeats_not_independent",
    ], latency_rows)
    (output_dir / "analysis.md").write_text(
        _analysis(run["dataset"], result["metrics"], result["comparisons"]), encoding="utf-8"
    )


def run_evaluation(
    dataset_path: str | Path,
    output_dir: str | Path,
    *,
    split: str = "all",
    strategies: list[str] | tuple[str, ...] = STRATEGIES,
    decisions_path: str | Path | None = None,
    r2_results_path: str | Path | None = None,
    hybrid_mode: str = "protect_only",
    confidence_threshold: float = 0.8,
    seed: int = 0,
    dry_run: bool = False,
    run_id: str = "semantic-evaluation",
    policy_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run an offline evaluation and write a self-contained artifact directory."""
    if split not in SPLITS:
        raise EvaluationError(f"invalid split: {split}")
    threshold = validate_threshold(confidence_threshold)
    _nonempty_string(run_id, "run_id")
    output_dir = Path(output_dir)
    if output_dir.exists():
        if not output_dir.is_dir():
            raise EvaluationError("output_dir must be a directory")
        if any(output_dir.iterdir()):
            raise EvaluationError("output_dir must be empty to avoid mixing independent runs")

    source_dataset = load_dataset(dataset_path)
    cases = select_cases(source_dataset, split)
    selected_dataset = dict(source_dataset)
    selected_dataset["cases"] = cases

    decisions: dict[str, dict[str, Any]] = {}
    native_results: dict[str, dict[str, Any]] = {}
    input_failures: list[dict[str, Any]] = []
    if decisions_path is not None:
        decisions, failures = load_jsonl(decisions_path, "decisions")
        input_failures.extend(failures)
    if r2_results_path is not None:
        native_results, failures = load_jsonl(r2_results_path, "r2_results")
        input_failures.extend(failures)

    result = evaluate(
        selected_dataset,
        decisions=decisions,
        r2_results=native_results,
        strategies=strategies,
        hybrid_mode=hybrid_mode,
        confidence_threshold=threshold,
        seed=seed,
    )
    result["input_failures"] = input_failures + result["input_failures"]
    selected_strategies = [strategy for strategy in STRATEGIES if strategy in strategies]

    dataset_info = {
        "path": str(dataset_path),
        "sha256": file_hash(dataset_path),
        "schema_version": source_dataset["schema_version"],
        "dataset_version": source_dataset["dataset_version"],
        "source": source_dataset["source"],
        "dataset_seed": source_dataset["seed"],
        "case_count": len(cases),
        "selected_split": split,
        "available_splits": {
            name: sum(case["split"] == name for case in source_dataset["cases"])
            for name in ("development", "test")
        },
    }
    args = {
        "dataset": str(dataset_path),
        "output_dir": str(output_dir),
        "split": split,
        "strategies": selected_strategies,
        "decisions": str(decisions_path) if decisions_path is not None else None,
        "r2_results": str(r2_results_path) if r2_results_path is not None else None,
        "hybrid_mode": hybrid_mode,
        "confidence_threshold": threshold,
        "seed": seed,
        "dry_run": dry_run,
        "run_id": run_id,
        "policy": str(policy_path) if policy_path is not None else None,
    }
    policy = None
    if policy_path is not None:
        try:
            policy = json.loads(Path(policy_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise EvaluationError(f"cannot read policy {policy_path}: {exc}") from exc
        if not isinstance(policy, dict):
            raise EvaluationError("policy must be a JSON object")
    skips: list[dict[str, Any]] = []
    if decisions_path is not None and result["missing_records"]["decisions"]:
        skips.append({
            "type": "skip", "input": "decisions",
            "case_ids": result["missing_records"]["decisions"], "reason": "missing_records",
        })
    if r2_results_path is not None and result["missing_records"]["r2_results"]:
        skips.append({
            "type": "skip", "input": "r2_results",
            "case_ids": result["missing_records"]["r2_results"], "reason": "missing_records",
        })
    if decisions_path is None and any(strategy in {"R3", "R4"} for strategy in selected_strategies):
        skips.append({"type": "skip", "strategies": ["R3", "R4"], "reason": "decisions_not_supplied"})
    if r2_results_path is None and ("R2" in selected_strategies or
                                    (hybrid_mode == "rule_simple_review" and "R4" in selected_strategies)):
        affected = ["R2"] if "R2" in selected_strategies else []
        if hybrid_mode == "rule_simple_review" and "R4" in selected_strategies:
            affected.append("R4")
        skips.append({"type": "skip", "strategies": affected, "reason": "r2_results_not_supplied"})

    if dry_run:
        return {
            "dry_run": True,
            "run_id": run_id,
            "dataset": dataset_info,
            "args": args,
            "strategy_config": _strategy_config(selected_strategies, hybrid_mode, threshold),
            "input_hashes": {
                "dataset": dataset_info["sha256"],
                "decisions": file_hash(decisions_path),
                "r2_results": file_hash(r2_results_path),
                "policy": file_hash(policy_path),
            },
            "policy": {
                "path": str(policy_path) if policy_path is not None else None,
                "sha256": file_hash(policy_path),
                "policy_revision": policy.get("policy_revision") if policy else None,
            },
            "status_counts": {
                strategy: result["metrics"]["strategies"][strategy]["status_counts"]
                for strategy in selected_strategies
            },
            "failures": result["input_failures"],
            "skips": skips,
            "missing_records": result["missing_records"],
            "would_write": [str(output_dir / name) for name in ARTIFACTS],
        }

    run = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "run_id": run_id,
        "git_sha": _git_sha(),
        "dataset": dataset_info,
        "args": args,
        "seed": seed,
        "strategy_config": _strategy_config(selected_strategies, hybrid_mode, threshold),
        "input_hashes": {
            "dataset": dataset_info["sha256"],
            "decisions": file_hash(decisions_path),
            "r2_results": file_hash(r2_results_path),
            "policy": file_hash(policy_path),
        },
        "policy": {
            "path": str(policy_path) if policy_path is not None else None,
            "sha256": file_hash(policy_path),
            "policy_revision": policy.get("policy_revision") if policy else None,
        },
        "runtime": _runtime_versions(),
        "failures": result["input_failures"],
        "skips": skips,
        "missing_records": result["missing_records"],
        "tuning": {
            "selection_split": "development",
            "frozen_from_recorded_args": True,
            "test_set_tuning_performed": False,
            "note": "Hybrid mode and threshold must be selected/frozen on development data only.",
        },
        "provenance": {
            "native_integration": False,
            "data_kind": "offline_composition_of_supplied_observations",
            "r2_approximation": False,
            "note": "No live router or model API is called by this evaluator.",
        },
    }
    _write_artifacts(output_dir, run, result)
    return run
