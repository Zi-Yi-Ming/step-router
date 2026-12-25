"""Metric computation for offline semantic routing evaluation."""

from __future__ import annotations

import math
import statistics
from itertools import combinations
from typing import Any

from .routing import DIFFICULTIES, FLASH, MODELS, STATUSES, STEP, is_number


def _rate(numerator: int, denominator: int) -> dict[str, Any]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": numerator / denominator if denominator else None,
    }


def _status_counts(predictions: list[dict[str, Any]]) -> dict[str, int]:
    counts = {status: 0 for status in STATUSES}
    for row in predictions:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    return counts


def _routing_metrics(cases: list[dict[str, Any]], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    pairs = list(zip(cases, predictions))
    routed = [(case, row) for case, row in pairs if row["status"] == "ok"]
    count = len(routed)
    preferred = sum(row["selected_model"] == case["preferred_model"] for case, row in routed)
    acceptable = sum(row["selected_model"] in case["acceptable_models"] for case, row in routed)
    flash = sum(row["selected_model"] == FLASH for _, row in routed)
    step5 = sum(row["selected_model"] == STEP for _, row in routed)

    unsafe_pairs = [(case, row) for case, row in routed if case["preferred_model"] == STEP]
    unsafe_eligible = sum(case["preferred_model"] == STEP for case, _ in pairs)
    unsafe = _rate(sum(row["selected_model"] == FLASH for _, row in unsafe_pairs), len(unsafe_pairs))

    flash_unacceptable_pairs = [
        (case, row) for case, row in routed if FLASH not in case["acceptable_models"]
    ]
    flash_unacceptable_eligible = sum(
        FLASH not in case["acceptable_models"] for case, _ in pairs
    )
    flash_unacceptable = _rate(
        sum(row["selected_model"] == FLASH for _, row in flash_unacceptable_pairs),
        len(flash_unacceptable_pairs),
    )

    step5_only_pairs = [
        (case, row) for case, row in routed if case["acceptable_models"] == [STEP]
    ]
    step5_only_eligible = sum(case["acceptable_models"] == [STEP] for case, _ in pairs)
    step5_only = _rate(
        sum(row["selected_model"] == FLASH for _, row in step5_only_pairs),
        len(step5_only_pairs),
    )

    flash_only_pairs = [
        (case, row) for case, row in routed
        if case["difficulty"] == "easy" and case["acceptable_models"] == [FLASH]
    ]
    flash_only_eligible = sum(
        case["difficulty"] == "easy" and case["acceptable_models"] == [FLASH]
        for case, _ in pairs
    )
    two_model_pairs = [
        (case, row) for case, row in routed
        if len(case["acceptable_models"]) == 2 and set(case["acceptable_models"]) == set(MODELS)
    ]
    two_model_eligible = sum(
        len(case["acceptable_models"]) == 2 and set(case["acceptable_models"]) == set(MODELS)
        for case, _ in pairs
    )
    flash_only_acceptable_pairs = [
        (case, row) for case, row in routed if case["acceptable_models"] == [FLASH]
    ]
    flash_only_acceptable_eligible = sum(
        case["acceptable_models"] == [FLASH] for case, _ in pairs
    )
    return {
        "sample_count": count,
        "preferred_agreement": _rate(preferred, count),
        "acceptable": _rate(acceptable, count),
        "flash": _rate(flash, count),
        "step5": _rate(step5, count),
        "step5_preferred_to_flash_rate": {
            **unsafe,
            "eligible_cases": unsafe_eligible,
            "unrouted_cases": unsafe_eligible - len(unsafe_pairs),
        },
        "unsafe_downgrade_rate": {
            **step5_only,
            "eligible_cases": step5_only_eligible,
            "unrouted_cases": step5_only_eligible - len(step5_only_pairs),
        },
        "over_routing_rate": {
            **_rate(
                sum(row["selected_model"] == STEP for _, row in flash_only_acceptable_pairs),
                len(flash_only_acceptable_pairs),
            ),
            "eligible_cases": flash_only_acceptable_eligible,
            "unrouted_cases": flash_only_acceptable_eligible - len(flash_only_acceptable_pairs),
        },
        "easy_over_routing_rate": {
            **_rate(sum(row["selected_model"] == STEP for _, row in flash_only_pairs), len(flash_only_pairs)),
            "eligible_cases": flash_only_eligible,
            "unrouted_cases": flash_only_eligible - len(flash_only_pairs),
        },
        "both_acceptable_selection": {
            "flash": _rate(
                sum(row["selected_model"] == FLASH for _, row in two_model_pairs),
                len(two_model_pairs),
            ),
            "step5": _rate(
                sum(row["selected_model"] == STEP for _, row in two_model_pairs),
                len(two_model_pairs),
            ),
            "eligible_cases": two_model_eligible,
            "unrouted_cases": two_model_eligible - len(two_model_pairs),
        },
        "unsafe_downgrade": {
            **unsafe,
            "eligible_cases": unsafe_eligible,
            "unrouted_cases": unsafe_eligible - len(unsafe_pairs),
        },
        "flash_unacceptable_downgrade": {
            **flash_unacceptable,
            "eligible_cases": flash_unacceptable_eligible,
            "unrouted_cases": flash_unacceptable_eligible - len(flash_unacceptable_pairs),
        },
        "over_routing": {
            "flash_only_easy": {
                **_rate(sum(row["selected_model"] == STEP for _, row in flash_only_pairs), len(flash_only_pairs)),
                "eligible_cases": flash_only_eligible,
                "unrouted_cases": flash_only_eligible - len(flash_only_pairs),
            },
            "two_model_acceptable": {
                **_rate(sum(row["selected_model"] == STEP for _, row in two_model_pairs), len(two_model_pairs)),
                "eligible_cases": two_model_eligible,
                "unrouted_cases": two_model_eligible - len(two_model_pairs),
            },
            "flash_only_acceptable": {
                **_rate(
                    sum(row["selected_model"] == STEP for _, row in flash_only_acceptable_pairs),
                    len(flash_only_acceptable_pairs),
                ),
                "eligible_cases": flash_only_acceptable_eligible,
                "unrouted_cases": flash_only_acceptable_eligible - len(flash_only_acceptable_pairs),
            },
        },
    }


def _difficulty_metrics(predictions: list[dict[str, Any]], role: str) -> dict[str, Any]:
    scored = [
        row for row in predictions
        if row["status"] == "ok" and row.get("semantic_difficulty") in DIFFICULTIES
    ]
    matrix = {actual: {predicted: 0 for predicted in DIFFICULTIES} for actual in DIFFICULTIES}
    for row in scored:
        matrix[row["case"]["difficulty"]][row["semantic_difficulty"]] += 1

    per_class: dict[str, Any] = {}
    f1_values: list[float] = []
    for label in DIFFICULTIES:
        support = sum(matrix[label].values())
        predicted = sum(matrix[actual][label] for actual in DIFFICULTIES)
        true_positive = matrix[label][label]
        if support == 0 and predicted == 0:
            precision = recall = f1 = None
        else:
            precision = true_positive / predicted if predicted else 0.0
            recall = true_positive / support if support else None
            f1 = (2 * precision * recall / (precision + recall)
                  if precision is not None and recall is not None and precision + recall else 0.0)
            if f1 is not None:
                f1_values.append(f1)
        per_class[label] = {
            "support": support,
            "predicted": predicted,
            "true_positive": true_positive,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    correct = sum(matrix[label][label] for label in DIFFICULTIES)
    count = len(scored)
    return {
        "role": role,
        "sample_count": count,
        "accuracy": correct / count if count else None,
        "macro_f1": sum(f1_values) / len(f1_values) if f1_values else None,
        "macro_f1_classes": [label for label in DIFFICULTIES if per_class[label]["f1"] is not None],
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def _percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _latency_metrics(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    samples = [float(row["latency_ms"]) for row in predictions if is_number(row.get("latency_ms"))]
    return {
        "unit": "ms",
        "sample_count": len(samples),
        "task_sample_count": len({row["case"]["id"] for row in predictions if is_number(row.get("latency_ms"))}),
        "family_sample_count": len({row["case"]["family_id"] for row in predictions if is_number(row.get("latency_ms"))}),
        "mean": statistics.fmean(samples) if samples else None,
        "p50": _percentile(samples, 0.50),
        "p95": _percentile(samples, 0.95),
        "p99": _percentile(samples, 0.99),
        "percentile_method": "linear_interpolation",
        "repeats_not_independent": True,
        "independence_note": "Descriptive observations only; repeats are not independent task samples.",
    }


def _normal_ci(differences: list[float]) -> tuple[float | None, float | None, str]:
    method = "approximate_normal_95ci"
    if len(differences) < 2:
        return None, None, method + "_insufficient_pairs"
    standard_error = statistics.stdev(differences) / math.sqrt(len(differences))
    estimate = statistics.fmean(differences)
    margin = 1.96 * standard_error
    return estimate - margin, estimate + margin, method


def _paired_metric(
    left_cases: list[dict[str, Any]],
    left: dict[str, dict[str, Any]],
    right: dict[str, dict[str, Any]],
    metric: str,
) -> dict[str, Any]:
    pairs: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for case in left_cases:
        left_row = left.get(case["id"])
        right_row = right.get(case["id"])
        if left_row and right_row and left_row["status"] == right_row["status"] == "ok":
            pairs.append((case, left_row, right_row))

    if metric == "latency_ms":
        measured = [(l, r) for _, l, r in pairs if is_number(l.get("latency_ms")) and is_number(r.get("latency_ms"))]
        differences = [float(l["latency_ms"]) - float(r["latency_ms"]) for l, r in measured]
        low, high, method = _normal_ci(differences)
        return {
            "metric": metric,
            "paired_n": len(differences),
            "left_numerator": None,
            "left_denominator": len(differences),
            "right_numerator": None,
            "right_denominator": len(differences),
            "difference": statistics.fmean(differences) if differences else None,
            "ci95_low": low,
            "ci95_high": high,
            "ci_method": method,
        }

    if metric in {
        "unsafe_downgrade", "flash_unacceptable_downgrade",
        "over_routing_flash_only_easy", "over_routing_flash_only_acceptable",
        "over_routing_two_model_acceptable",
        "step5_preferred_to_flash_rate", "unsafe_downgrade_rate",
        "over_routing_rate", "easy_over_routing_rate",
        "both_acceptable_flash_rate", "both_acceptable_step5_rate",
    }:
        if metric in {"unsafe_downgrade", "step5_preferred_to_flash_rate"}:
            pairs = [(case, l, r) for case, l, r in pairs if case["preferred_model"] == STEP]
        elif metric == "unsafe_downgrade_rate":
            pairs = [(case, l, r) for case, l, r in pairs if case["acceptable_models"] == [STEP]]
        elif metric == "flash_unacceptable_downgrade":
            pairs = [(case, l, r) for case, l, r in pairs if FLASH not in case["acceptable_models"]]
        elif metric in {"over_routing_flash_only_easy", "easy_over_routing_rate"}:
            pairs = [(case, l, r) for case, l, r in pairs
                     if case["difficulty"] == "easy" and case["acceptable_models"] == [FLASH]]
        elif metric in {"over_routing_flash_only_acceptable", "over_routing_rate"}:
            pairs = [(case, l, r) for case, l, r in pairs if case["acceptable_models"] == [FLASH]]
        else:
            pairs = [(case, l, r) for case, l, r in pairs
                     if len(case["acceptable_models"]) == 2 and set(case["acceptable_models"]) == set(MODELS)]

    def value(case: dict[str, Any], row: dict[str, Any]) -> int:
        model = row["selected_model"]
        if metric == "preferred_agreement":
            return int(model == case["preferred_model"])
        if metric == "acceptable_rate":
            return int(model in case["acceptable_models"])
        if metric == "flash_rate":
            return int(model == FLASH)
        if metric == "step5_rate":
            return int(model == STEP)
        if metric in {
            "unsafe_downgrade", "flash_unacceptable_downgrade",
            "step5_preferred_to_flash_rate", "unsafe_downgrade_rate",
            "both_acceptable_flash_rate",
        }:
            return int(model == FLASH)
        return int(model == STEP)

    left_values = [value(case, left_row) for case, left_row, _ in pairs]
    right_values = [value(case, right_row) for case, _, right_row in pairs]
    differences = [l - r for l, r in zip(left_values, right_values)]
    low, high, method = _normal_ci(differences)
    count = len(pairs)
    return {
        "metric": metric,
        "paired_n": count,
        "left_numerator": sum(left_values),
        "left_denominator": count,
        "right_numerator": sum(right_values),
        "right_denominator": count,
        "difference": (sum(left_values) - sum(right_values)) / count if count else None,
        "ci95_low": low,
        "ci95_high": high,
        "ci_method": method,
    }


def build_comparisons(
    cases: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    strategies: list[str],
) -> list[dict[str, Any]]:
    by_strategy = {
        strategy: {row["case"]["id"]: row for row in predictions if row["strategy"] == strategy}
        for strategy in strategies
    }
    metric_names = (
        "preferred_agreement", "acceptable_rate", "flash_rate", "step5_rate",
        "unsafe_downgrade", "flash_unacceptable_downgrade", "over_routing_flash_only_easy",
        "over_routing_flash_only_acceptable",
        "over_routing_two_model_acceptable", "latency_ms",
        "step5_preferred_to_flash_rate", "unsafe_downgrade_rate",
        "over_routing_rate", "easy_over_routing_rate",
        "both_acceptable_flash_rate", "both_acceptable_step5_rate",
    )
    return [
        {
            "left_strategy": left,
            "right_strategy": right,
            "metrics": [
                _paired_metric(cases, by_strategy[left], by_strategy[right], metric)
                for metric in metric_names
            ],
        }
        for left, right in combinations(strategies, 2)
    ]


def _scenario_case_ids(cases: list[dict[str, Any]], scenario: str) -> set[str]:
    selected: set[str] = set()
    normalized_scenario = scenario.strip().lower().replace("-", "_").replace(" ", "_")
    for case in cases:
        category = case["category"].strip().lower().replace("-", "_").replace(" ", "_")
        tags = {tag.strip().lower().replace("-", "_").replace(" ", "_") for tag in case["tags"]}
        if scenario == "history-dependent":
            match = case["requires_history"] or category == normalized_scenario or normalized_scenario in tags
        else:
            match = category == normalized_scenario or normalized_scenario in tags
        if match:
            selected.add(case["id"])
    return selected


def summarize_strategy(
    strategy: str,
    cases: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    summary = {
        "status_counts": _status_counts(predictions),
        "model_routing": _routing_metrics(cases, predictions),
        "latency": _latency_metrics(predictions),
    }
    summary["unsafe_downgrade"] = summary["model_routing"]["unsafe_downgrade"]
    summary["flash_unacceptable_downgrade"] = summary["model_routing"]["flash_unacceptable_downgrade"]
    summary["over_routing"] = summary["model_routing"]["over_routing"]
    summary["difficulty"] = (
        _difficulty_metrics(predictions, "classifier" if strategy == "R3" else "diagnostic")
        if strategy in {"R3", "R4"} else None
    )

    slice_specs = [(f"language:{language}", {case["id"] for case in cases if case["language"] == language})
                   for language in ("zh", "en", "mixed")]
    for scenario in ("coding", "reasoning", "debugging", "tool_calling", "history-dependent", "keyword_conflict"):
        slice_specs.append((f"scenario:{scenario}", _scenario_case_ids(cases, scenario)))
    slices: dict[str, Any] = {}
    for name, ids in slice_specs:
        slice_cases = [case for case in cases if case["id"] in ids]
        slice_predictions = [row for row in predictions if row["case"]["id"] in ids]
        slices[name] = {
            "case_count": len(slice_cases),
            "status_counts": _status_counts(slice_predictions),
            "model_routing": _routing_metrics(slice_cases, slice_predictions),
            "latency": _latency_metrics(slice_predictions),
        }
        if strategy in {"R3", "R4"}:
            slices[name]["difficulty"] = _difficulty_metrics(
                slice_predictions, "classifier" if strategy == "R3" else "diagnostic"
            )
    summary["scenario_slices"] = slices
    return summary


def compute_metrics(
    cases: list[dict[str, Any]], predictions: list[dict[str, Any]], strategies: list[str]
) -> dict[str, Any]:
    return {
        "strategies": {
            strategy: summarize_strategy(
                strategy,
                cases,
                [row for row in predictions if row["strategy"] == strategy],
            )
            for strategy in strategies
        }
    }
