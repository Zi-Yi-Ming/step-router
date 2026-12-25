from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from step_router.semantic_evaluation.routing import EvaluationError
from step_router.semantic_evaluation.vela_comparison import CONTROL_NAMES, build_comparison

INPUT_CONTROLS = {
    "r2_results": "r2_native_rules",
    "kai_decisions": "kai_standalone",
    "vela_decisions": "vela_standalone",
    "pico_decisions": "pico_standalone",
    "kai_native_results": "kai_native_semantic_router",
    "vela_native_results": "vela_native_semantic_router",
    "pico_native_results": "pico_native_semantic_router",
}
ARTIFACTS = (
    "comparison.json", "metrics.csv", "bootstrap.csv", "route_migrations.csv",
    "transitions.csv", "performance.csv", "consensus.csv", "pareto.csv",
    "resource_metrics.csv", "slices.csv", "strict_unsafe.csv", "error_sets.csv",
    "all_flash.csv", "disagreement_distribution.csv", "hard_analysis.csv",
    "r2_complementarity.csv", "analysis.md",
)


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a read-only paired Kai/Vela/Pico semantic-routing comparison")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--r2-results", type=Path, required=True)
    parser.add_argument("--kai-decisions", type=Path, required=True)
    parser.add_argument("--vela-decisions", type=Path, required=True)
    parser.add_argument("--pico-decisions", type=Path, required=True)
    parser.add_argument("--kai-native-results", type=Path, required=True)
    parser.add_argument("--vela-native-results", type=Path, required=True)
    parser.add_argument("--pico-native-results", type=Path, required=True)
    parser.add_argument("--kai-latency-samples", type=Path)
    parser.add_argument("--vela-latency-samples", type=Path)
    parser.add_argument("--pico-latency-samples", type=Path)
    parser.add_argument("--resource-metrics", type=Path, help="JSON control mapping with optional resource measurements.")
    parser.add_argument(
        "--run-metadata", action="append", default=[], metavar="CONTROL=PATH",
        help="Repeatable run metadata JSON; CONTROL is one of the seven comparison control names.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("all", "development", "test"), default="test")
    parser.add_argument("--automatic-only", action="store_true")
    parser.add_argument("--resamples", type=positive_int, default=5000)
    parser.add_argument("--seed", type=int, default=20261225)
    return parser


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise EvaluationError(f"cannot read JSONL {path}: {exc}") from exc
    records = []
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EvaluationError(f"invalid JSON in {path}:{line_number}: {exc.msg}") from exc
        if not isinstance(value, dict):
            raise EvaluationError(f"{path}:{line_number}: record must be an object")
        records.append(value)
    return records


def records_for_control(records: list[dict[str, Any]], control: str) -> list[dict[str, Any]]:
    tagged = [row for row in records if row.get("control") is not None]
    if not tagged:
        return records
    if len(tagged) != len(records):
        raise EvaluationError("cannot mix control-tagged and untagged records")
    return [row for row in tagged if row.get("control") == control]


def record_key(record: dict[str, Any]) -> tuple[Any, Any] | None:
    nested = record.get("case")
    case_id = record.get("id", record.get("case_id"))
    if case_id is None and isinstance(nested, dict):
        case_id = nested.get("id")
    if not isinstance(case_id, str) or type(record.get("repeat_index")) is not int:
        return None
    return case_id, record["repeat_index"]


def merge_latency_samples(
    decisions: list[dict[str, Any]], samples: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged = list(decisions)
    positions = {}
    for index, row in enumerate(merged):
        key = record_key(row)
        if key is not None:
            positions[key] = index
    sample_keys = set()
    for row in samples:
        key = record_key(row)
        if key is None:
            merged.append(row)
        elif key in sample_keys:
            # Preserve duplicate sample records so API validation can reject them.
            merged.append(row)
        elif key in positions:
            index = positions[key]
            merged[index] = {**row, **merged[index]}
        else:
            positions[key] = len(merged)
            merged.append(dict(row))
        if key is not None:
            sample_keys.add(key)
    return merged


def load_metadata(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise EvaluationError(f"cannot read run metadata {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise EvaluationError(f"invalid run metadata JSON {path}: {exc.msg}") from exc


def parse_metadata_args(values: list[str]) -> dict[str, Path]:
    result = {}
    for value in values:
        control, separator, raw_path = value.partition("=")
        if not separator or control not in CONTROL_NAMES or not raw_path:
            raise EvaluationError(f"invalid --run-metadata {value!r}; expected CONTROL=PATH")
        if control in result:
            raise EvaluationError(f"duplicate --run-metadata control {control!r}")
        result[control] = Path(raw_path)
    return result


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def _markdown_value(value: Any) -> Any:
    return "" if value is None else value


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})


def _metric_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for control, summary in result["controls"].items():
        routing = summary["model_routing"]
        difficulty = summary.get("difficulty") or {}
        row = {
            "control": control,
            "status_counts": summary["status_counts"],
            "quality_case_count": summary["quality_case_count"],
            "quality_family_count": summary["quality_family_count"],
            "effective_case_count": summary["effective_case_count"],
            "effective_family_count": summary["effective_family_count"],
            "difficulty_accuracy": difficulty.get("accuracy"),
            "difficulty_macro_f1": difficulty.get("macro_f1"),
        }
        for name, metric in (
            ("preferred_accuracy", routing["preferred_agreement"]),
            ("acceptable_routing_rate", routing["acceptable"]),
            ("step5_preferred_to_flash_rate", routing["step5_preferred_to_flash_rate"]),
            ("unsafe_downgrade_rate", routing["unsafe_downgrade_rate"]),
            ("over_routing_rate", routing["over_routing_rate"]),
            ("easy_over_routing_rate", routing["easy_over_routing_rate"]),
            ("flash_rate", routing["flash"]),
        ):
            for field in ("numerator", "denominator", "rate"):
                row[f"{name}_{field}"] = metric[field]
        rows.append(row)
    return rows


def _bootstrap_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"pair": pair, "metric": metric, **values}
        for pair, metrics in result["paired_bootstrap"].items()
        for metric, values in metrics.items()
    ]


def _migration_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for name, migration in result["route_migrations"].items():
        for left_model, right_row in migration["matrix"].items():
            for right_model, count in right_row.items():
                rows.append({
                    "migration": name,
                    "left_model": left_model,
                    "right_model": right_model,
                    "count": count,
                    "paired_case_count": migration["paired_case_count"],
                    "effective_family_count": migration["effective_family_count"],
                })
    return rows


def _transition_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for scope, groups in result["transitions"].items():
        for transition_type, transitions in groups.items():
            rows.extend({"scope": scope, "transition_type": transition_type, **row} for row in transitions)
    return rows


def _consensus_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"scope": scope, **row}
        for scope, summary in result.get("three_model_consensus", {}).items()
        for row in summary["cases"]
    ]


def _pareto_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for name, latency_key in (
        ("pareto_analysis", "p95_model_only_forward_latency"),
        ("native_e2e_pareto_analysis", "p95_native_e2e_latency"),
    ):
        analysis = result[name]
        rows.extend(
            {"analysis": name, "control": control, **analysis["candidates"][control], "frontier": True}
            for control in analysis["frontier"]
        )
    return rows


def _resource_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"control": control, **values} for control, values in result["resource_metrics"].items()]


def _slice_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for slice_name, summary in result["slices"].items():
        for control, metrics in summary["controls"].items():
            rows.append({
                "slice": slice_name,
                "control": control,
                "case_count": summary["case_count"],
                "family_count": summary["family_count"],
                "effective_case_count": metrics["effective_case_count"],
                "effective_family_count": metrics["effective_family_count"],
                "preferred_accuracy_numerator": metrics["preferred_accuracy"]["numerator"],
                "preferred_accuracy_denominator": metrics["preferred_accuracy"]["denominator"],
                "preferred_accuracy_rate": metrics["preferred_accuracy"]["rate"],
                "acceptable_routing_rate": metrics["acceptable_routing_rate"]["rate"],
                "unsafe_downgrade_rate": metrics["unsafe_downgrade_rate"]["rate"],
            })
    return rows


def _strict_unsafe_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    analysis = result["strict_unsafe_analysis"]
    return [
        {
            "model": model,
            "eligible_case_count": analysis["eligible_case_count"],
            "count": value["count"],
            "case_ids": value["case_ids"],
        }
        for model, value in analysis["models"].items()
    ]


def _error_set_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for definition, analysis in result["error_set_analysis"].items():
        rows.append({"definition": definition, "scope": "all_three", "model_or_pair": "all", "count": len(analysis["all_three"]), "case_ids": analysis["all_three"]})
        for pair, case_ids in analysis["pairwise"].items():
            rows.append({"definition": definition, "scope": "pairwise", "model_or_pair": pair, "count": len(case_ids), "case_ids": case_ids})
        for model, case_ids in analysis["unique"].items():
            rows.append({"definition": definition, "scope": "unique", "model_or_pair": model, "count": len(case_ids), "case_ids": case_ids})
    return rows


def _all_flash_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    analysis = result["all_flash_composition"]
    return [{
        "case_count": analysis["case_count"],
        "case_ids": analysis["case_ids"],
        **analysis["acceptable_sets"],
    }]


def _disagreement_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    analysis = result["disagreement_analysis"]
    if analysis is None:
        return []
    rows = []
    for dimension in ("by_category", "by_language", "by_difficulty"):
        for value, count in analysis[dimension].items():
            rows.append({"dimension": dimension, "value": value, "count": count})
    return rows


def _hard_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for model, analysis in result["hard_analysis"].items():
        rows.append({
            "model": model,
            "hard_case_count": analysis["hard_case_count"],
            "predicted_easy": analysis["predicted_difficulty"]["easy"],
            "predicted_medium": analysis["predicted_difficulty"]["medium"],
            "predicted_hard": analysis["predicted_difficulty"]["hard"],
            "unknown_difficulty": analysis["unknown_difficulty"],
            "preferred_error_case_ids": analysis["preferred_error_case_ids"],
            "unacceptable_route_case_ids": analysis["unacceptable_route_case_ids"],
        })
    return rows


def _r2_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    analysis = result["r2_complementarity"]
    for model, strict in analysis["strict_unsafe"].items():
        over = analysis["over_routing_correction"][model]
        rows.append({
            "model": model,
            "semantic_strict_unsafe_case_ids": strict["semantic_strict_unsafe_case_ids"],
            "r2_step5_case_ids": strict["r2_step5_case_ids"],
            "r2_flash_case_ids": strict["r2_flash_case_ids"],
            "coverage_rate": strict["coverage_rate"],
            "r2_over_routing_case_ids": over["r2_over_routing_case_ids"],
            "semantic_corrected_to_flash_case_ids": over["semantic_corrected_to_flash_case_ids"],
            "semantic_still_step5_case_ids": over["semantic_still_step5_case_ids"],
        })
    return rows


def _performance_observation_fields(summary: dict[str, Any]) -> dict[str, Any]:
    failure_latency = summary.get("failure_latency") or {}
    return {
        "success_count": summary.get("success_count"),
        "failure_count": summary.get("failure_count"),
        "missing_observation_count": summary.get("missing_observation_count"),
        "failure_latency_sample_count": failure_latency.get("sample_count"),
        "failure_latency_task_sample_count": failure_latency.get("task_sample_count"),
        "failure_latency_family_sample_count": failure_latency.get("family_sample_count"),
        "failure_latency_mean": failure_latency.get("mean"),
        "failure_latency_p50": failure_latency.get("p50"),
        "failure_latency_p95": failure_latency.get("p95"),
        "failure_latency_p99": failure_latency.get("p99"),
    }


def _paired_performance_row(section: str, name: str, summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "section": section, "model_or_comparison": name,
        **_performance_observation_fields(summary),
        "paired_observation_count": summary["paired_observation_count"],
        "paired_case_count": summary["paired_case_count"],
        "paired_family_count": summary["paired_family_count"],
        "mean": summary.get("mean"), "p50": summary.get("p50"), "p95": summary.get("p95"),
        "p99": summary.get("p99"), "unit": summary.get("unit"),
        "difference_definition": summary["difference_definition"],
    }


def _performance_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    performance = result["performance"]
    rows = []
    for section in ("model_only_forward", "native_e2e"):
        for model, summary in performance[section].items():
            if not isinstance(summary, dict):
                continue
            rows.append({
                "section": section,
                "model_or_comparison": model,
                "sample_count": summary.get("sample_count"),
                "task_sample_count": summary.get("task_sample_count"),
                "family_sample_count": summary.get("family_sample_count"),
                **_performance_observation_fields(summary),
                "mean": summary.get("mean"),
                "p50": summary.get("p50"),
                "p95": summary.get("p95"),
                "p99": summary.get("p99"),
                "unit": summary.get("unit"),
            })
    for model, regimes in performance["native_e2e_by_entry"].items():
        for regime, summary in regimes.items():
            rows.append({
                "section": "native_e2e_by_entry",
                "model_or_comparison": f"{model}:{regime}",
                "sample_count": summary.get("sample_count"),
                "task_sample_count": summary.get("task_sample_count"),
                "family_sample_count": summary.get("family_sample_count"),
                **_performance_observation_fields(summary),
                "mean": summary.get("mean"),
                "p50": summary.get("p50"),
                "p95": summary.get("p95"),
                "p99": summary.get("p99"),
                "unit": summary.get("unit"),
            })
    for model, summary in performance["paired_native_minus_r2"].items():
        rows.append(_paired_performance_row("paired_native_minus_r2", model, summary))
    for comparison, scopes in performance.items():
        if not comparison.startswith("paired_") or comparison == "paired_native_minus_r2":
            continue
        for scope, summary in scopes.items():
            rows.append(_paired_performance_row(comparison, scope, summary))
    return rows


def _analysis(result: dict[str, Any]) -> str:
    metadata = result["metadata"]
    lines = [
        "# Kai, Vela, and Pico semantic-routing comparison",
        "",
        "Read-only offline composition of supplied observations. No model, Docker, network, or real Step API calls are made.",
        "Quality labels are synthetic policy references, not verified real-backend answer quality.",
        "",
        f"Split: `{metadata['split']}`; automatic-only: `{str(metadata['automatic_only']).lower()}`; "
        f"cases: {metadata['case_count']}; families: {metadata['family_count']}; quality repeat: 0.",
        "",
        "## Control quality",
        "",
        "| Control | Effective cases | Preferred accuracy | Acceptable routing | Strict unsafe downgrade | Flash rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for control, summary in result["controls"].items():
        preferred = summary["preferred_accuracy"]
        acceptable = summary["acceptable_routing_rate"]
        unsafe = summary["unsafe_downgrade_rate"]
        flash = summary["flash_rate"]
        lines.append(
            f"| {control} | {summary['effective_case_count']} | {preferred['numerator']}/{preferred['denominator']} "
            f"({preferred['rate']}) | {acceptable['numerator']}/{acceptable['denominator']} ({acceptable['rate']}) | "
            f"{unsafe['numerator']}/{unsafe['denominator']} ({unsafe['rate']}) | "
            f"{flash['numerator']}/{flash['denominator']} ({flash['rate']}) |"
        )
    lines.extend([
        "",
        "## Language and coding slices",
        "",
        "| Slice | Control | Cases | Effective cases | Preferred accuracy | Acceptable routing | Strict unsafe downgrade |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for slice_name, summary in result["slices"].items():
        for control, metrics in summary["controls"].items():
            preferred = metrics["preferred_accuracy"]
            acceptable = metrics["acceptable_routing_rate"]
            unsafe = metrics["unsafe_downgrade_rate"]
            lines.append(
                f"| {slice_name} | {control} | {summary['case_count']} | {metrics['effective_case_count']} | "
                f"{preferred['numerator']}/{preferred['denominator']} ({preferred['rate']}) | "
                f"{acceptable['numerator']}/{acceptable['denominator']} ({acceptable['rate']}) | "
                f"{unsafe['numerator']}/{unsafe['denominator']} ({unsafe['rate']}) |"
            )
    lines.extend([
        "",
        "## Paired family bootstrap",
        "",
        "Intervals resample whole families with shared indices across controls and metrics. Technical repeats are excluded.",
        "",
        "| Pair | Metric | Difference (left minus right) | 95% interval | Paired cases | Families |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for pair, metrics in result["paired_bootstrap"].items():
        for metric, values in metrics.items():
            interval = (
                f"[{values['ci95_low']}, {values['ci95_high']}]"
                if values["ci95_low"] is not None and values["ci95_high"] is not None else "null"
            )
            lines.append(
                f"| {pair} | {metric} | {values['difference']} | {interval} | "
                f"{values['paired_case_count']} | {values['family_count']} |"
            )
    lines.extend([
        "",
        "## Route migration",
        "",
        "| Migration | Step 5 -> Step 5 | Step 5 -> Flash | Flash -> Step 5 | Flash -> Flash |",
        "|---|---:|---:|---:|---:|",
    ])
    for name, migration in result["route_migrations"].items():
        matrix = migration["matrix"]
        lines.append(
            f"| {name} | {matrix['step-5']['step-5']} | {matrix['step-5']['step-3.7-flash']} | "
            f"{matrix['step-3.7-flash']['step-5']} | {matrix['step-3.7-flash']['step-3.7-flash']} |"
        )
    lines.extend([
        "",
        "## Correctness transitions",
        "",
        "| Scope | Transition | Cases |",
        "|---|---|---:|",
    ])
    for scope, groups in result["transitions"].items():
        for transition_type, transitions in groups.items():
            lines.append(f"| {scope} | {transition_type} | {len(transitions)} |")
    consensus = result.get("three_model_consensus")
    if consensus:
        lines.extend([
            "",
            "## Three-model consensus",
            "",
            "| Scope | Paired cases | Unanimous route | Route disagreement | Unanimous correct | Correctness disagreement |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for scope, summary in consensus.items():
            counts = summary["summary"]
            lines.append(
                f"| {scope} | {counts['paired_case_count']} | {counts['unanimous_route_cases']} | "
                f"{counts['route_disagreement_cases']} | {counts['unanimous_correct_cases']} | "
                f"{counts['correctness_disagreement_cases']} |"
            )
    lines.extend([
        "",
        "## Descriptive performance",
        "",
        "Latency metrics use successful valid observations only; failures and missing observations are counted separately. "
        "Failure latency uses observed latency_ms. All repeats are observations only and are not independent quality samples. "
        "Paired values match case and repeat.",
        "",
        "| Comparison | Paired observations | Mean difference (ms) | p50 (ms) | p95 (ms) |",
        "|---|---:|---:|---:|---:|",
    ])
    for model, summary in result["performance"]["paired_native_minus_r2"].items():
        lines.append(
            f"| {model} native minus R2 | {summary['paired_observation_count']} | {summary['mean']} | "
            f"{summary['p50']} | {summary['p95']} |"
        )
    for name, scopes in result["performance"].items():
        if not name.startswith("paired_") or name == "paired_native_minus_r2":
            continue
        for scope, summary in scopes.items():
            lines.append(
                f"| {name} ({scope}) | {summary['paired_observation_count']} | {summary['mean']} | "
                f"{summary['p50']} | {summary['p95']} |"
            )
    pareto = result["pareto_analysis"]
    lines.extend([
        "",
        "## Pareto analysis",
        "",
        "Objectives: maximize preferred accuracy; minimize strict unsafe downgrade rate, P95 model-only forward latency, and peak working set bytes. "
        "Controls missing an objective are excluded rather than imputed.",
        "",
        "| Frontier control | Preferred accuracy | Strict unsafe downgrade | P95 forward (ms) | Peak working set (bytes) |",
        "|---|---:|---:|---:|---:|",
    ])
    for control in pareto["frontier"]:
        values = pareto["candidates"][control]
        lines.append(
            f"| {control} | {values['preferred_accuracy']} | {values['unsafe_downgrade_rate']} | "
            f"{values['p95_model_only_forward_latency']} | {values['peak_container_memory_bytes']} |"
        )
    native_pareto = result["native_e2e_pareto_analysis"]
    lines.extend([
        "",
        "### Native E2E Pareto",
        "",
        "This frontier uses Native E2E P95 and model-runtime-only peak container memory; it is not total Router+runtime memory.",
        "",
        "| Frontier control | Preferred accuracy | Strict unsafe downgrade | P95 Native E2E (ms) | Model-runtime peak container memory (bytes) |",
        "|---|---:|---:|---:|---:|",
    ])
    for control in native_pareto["frontier"]:
        values = native_pareto["candidates"][control]
        lines.append(
            f"| {control} | {values['preferred_accuracy']} | {values['unsafe_downgrade_rate']} | "
            f"{values['p95_native_e2e_latency']} | {values['peak_container_memory_bytes']} |"
        )
    lines.extend([
        "",
        "## Resource metrics",
        "",
        "Blank cells are missing observations, not zero.",
        "",
        "| Control | Peak container memory (bytes) | Cold start (ms) | CPU | Model file (bytes) |",
        "|---|---:|---:|---:|---:|",
    ])
    for control, resources in result["resource_metrics"].items():
        lines.append(
            f"| {control} | {_markdown_value(resources['peak_container_memory_bytes'])} | "
            f"{_markdown_value(resources['cold_start_ms'])} | {_markdown_value(resources['cpu'])} | "
            f"{_markdown_value(resources['model_file_bytes'])} |"
        )
    return "\n".join(lines).rstrip() + "\n"


def write_artifacts(output_dir: Path, result: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    metric_fields = [
        "control", "status_counts", "quality_case_count", "quality_family_count",
        "effective_case_count", "effective_family_count", "difficulty_accuracy", "difficulty_macro_f1",
    ]
    for name in (
        "preferred_accuracy", "acceptable_routing_rate", "step5_preferred_to_flash_rate",
        "unsafe_downgrade_rate", "over_routing_rate", "easy_over_routing_rate", "flash_rate",
    ):
        metric_fields.extend(f"{name}_{field}" for field in ("numerator", "denominator", "rate"))
    _write_csv(output_dir / "metrics.csv", metric_fields, _metric_rows(result))
    _write_csv(output_dir / "bootstrap.csv", [
        "pair", "metric", "difference", "ci95_low", "ci95_high", "method", "resamples",
        "valid_resamples", "skipped_zero_denominator", "seed", "family_count", "case_count",
        "paired_case_count", "paired_family_count", "metric_case_count", "metric_family_count",
        "sample_counts", "implementation", "sha256",
        "shared_resampling_indices_across_strategies_and_metrics", "repeat_handling",
    ], _bootstrap_rows(result))
    _write_csv(output_dir / "route_migrations.csv", [
        "migration", "left_model", "right_model", "count", "paired_case_count", "effective_family_count",
    ], _migration_rows(result))
    transition_fields = [
        "scope", "transition_type", "id", "family_id", "language", "category", "difficulty",
        "preferred_model", "acceptable_models", "requires_history", "active_tool_loop", "split",
        "tags", "explicit_model", "source", "kai_selected_model", "vela_selected_model", "pico_selected_model",
        "kai_semantic_difficulty", "vela_semantic_difficulty", "pico_semantic_difficulty", "transition",
    ]
    _write_csv(output_dir / "transitions.csv", transition_fields, _transition_rows(result))
    _write_csv(output_dir / "performance.csv", [
        "section", "model_or_comparison", "sample_count", "task_sample_count", "family_sample_count",
        "success_count", "failure_count", "missing_observation_count", "failure_latency_sample_count",
        "failure_latency_task_sample_count", "failure_latency_family_sample_count", "failure_latency_mean",
        "failure_latency_p50", "failure_latency_p95", "failure_latency_p99",
        "paired_observation_count", "paired_case_count", "paired_family_count", "unit", "mean", "p50",
        "p95", "p99", "difference_definition",
    ], _performance_rows(result))
    _write_csv(output_dir / "consensus.csv", [
        "scope", "id", "family_id", "preferred_model", "selected_models", "correct_models",
        "unanimous_route", "unanimous_correct", "route_disagreement", "correctness_disagreement",
    ], _consensus_rows(result))
    _write_csv(output_dir / "pareto.csv", [
        "analysis", "control", "preferred_accuracy", "unsafe_downgrade_rate",
        "p95_model_only_forward_latency", "p95_native_e2e_latency",
        "peak_container_memory_bytes", "frontier",
    ], _pareto_rows(result))
    _write_csv(output_dir / "resource_metrics.csv", [
        "control", "peak_container_memory_bytes", "cold_start_ms", "cpu", "model_file_bytes",
    ], _resource_rows(result))
    _write_csv(output_dir / "slices.csv", [
        "slice", "control", "case_count", "family_count", "effective_case_count", "effective_family_count",
        "preferred_accuracy_numerator", "preferred_accuracy_denominator", "preferred_accuracy_rate",
        "acceptable_routing_rate", "unsafe_downgrade_rate",
    ], _slice_rows(result))
    _write_csv(output_dir / "strict_unsafe.csv", [
        "model", "eligible_case_count", "count", "case_ids",
    ], _strict_unsafe_rows(result))
    _write_csv(output_dir / "error_sets.csv", [
        "definition", "scope", "model_or_pair", "count", "case_ids",
    ], _error_set_rows(result))
    _write_csv(output_dir / "all_flash.csv", [
        "case_count", "case_ids", "step5_only", "flash_only", "both",
    ], _all_flash_rows(result))
    _write_csv(output_dir / "disagreement_distribution.csv", [
        "dimension", "value", "count",
    ], _disagreement_rows(result))
    _write_csv(output_dir / "hard_analysis.csv", [
        "model", "hard_case_count", "predicted_easy", "predicted_medium", "predicted_hard",
        "unknown_difficulty", "preferred_error_case_ids", "unacceptable_route_case_ids",
    ], _hard_rows(result))
    _write_csv(output_dir / "r2_complementarity.csv", [
        "model", "semantic_strict_unsafe_case_ids", "r2_step5_case_ids", "r2_flash_case_ids",
        "coverage_rate", "r2_over_routing_case_ids", "semantic_corrected_to_flash_case_ids",
        "semantic_still_step5_case_ids",
    ], _r2_rows(result))
    (output_dir / "analysis.md").write_text(_analysis(result), encoding="utf-8")


def _provenance(args: argparse.Namespace, metadata_paths: dict[str, Path]) -> dict[str, Any]:
    input_paths = {
        "dataset": args.dataset,
        **{name: getattr(args, name) for name in INPUT_CONTROLS},
    }
    if args.kai_latency_samples is not None:
        input_paths["kai_latency_samples"] = args.kai_latency_samples
    if args.vela_latency_samples is not None:
        input_paths["vela_latency_samples"] = args.vela_latency_samples
    if args.pico_latency_samples is not None:
        input_paths["pico_latency_samples"] = args.pico_latency_samples
    if args.resource_metrics is not None:
        input_paths["resource_metrics"] = args.resource_metrics
    hashes = {name: {"path": str(path), "sha256": sha256_file(path)} for name, path in input_paths.items()}
    run_metadata = {
        control: {"path": str(path), "sha256": sha256_file(path), "value": load_metadata(path)}
        for control, path in metadata_paths.items()
    }
    return {
        "inputs": hashes,
        "run_metadata": run_metadata,
        "network_calls": False,
        "model_calls": False,
        "docker_calls": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        metadata_paths = parse_metadata_args(args.run_metadata)
        if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
            raise EvaluationError("output_dir must be empty to avoid mixing independent comparisons")
        dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
        loaded = {
            name: records_for_control(load_jsonl(getattr(args, name)), control)
            for name, control in INPUT_CONTROLS.items()
        }
        if args.kai_latency_samples is not None:
            samples = records_for_control(load_jsonl(args.kai_latency_samples), "kai_standalone")
            loaded["kai_decisions"] = merge_latency_samples(loaded["kai_decisions"], samples)
        if args.vela_latency_samples is not None:
            samples = records_for_control(load_jsonl(args.vela_latency_samples), "vela_standalone")
            loaded["vela_decisions"] = merge_latency_samples(loaded["vela_decisions"], samples)
        if args.pico_latency_samples is not None:
            samples = records_for_control(load_jsonl(args.pico_latency_samples), "pico_standalone")
            loaded["pico_decisions"] = merge_latency_samples(loaded["pico_decisions"], samples)
        resource_metrics = None
        if args.resource_metrics is not None:
            resource_metrics = json.loads(args.resource_metrics.read_text(encoding="utf-8"))
        result = build_comparison(
            dataset,
            loaded["r2_results"],
            loaded["kai_decisions"],
            loaded["vela_decisions"],
            loaded["kai_native_results"],
            loaded["vela_native_results"],
            pico_decisions=loaded["pico_decisions"],
            pico_native_results=loaded["pico_native_results"],
            resource_metrics=resource_metrics,
            split=args.split,
            automatic_only=args.automatic_only,
            resamples=args.resamples,
            seed=args.seed,
        )
        result["provenance"] = _provenance(args, metadata_paths)
        write_artifacts(args.output_dir, result)
    except (EvaluationError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "status": "completed",
        "output_dir": str(args.output_dir),
        "case_count": result["metadata"]["case_count"],
        "family_count": result["metadata"]["family_count"],
        "artifacts": list(ARTIFACTS),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
