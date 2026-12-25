from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STEP = "step-5"
FLASH = "step-3.7-flash"
MODELS = {STEP, FLASH}
METRICS = (
    "preferred_agreement",
    "acceptable_rate",
    "flash_rate",
    "step5_rate",
    "step5_preferred_to_flash_rate",
    "unsafe_downgrade_rate",
    "over_routing_rate",
    "easy_over_routing_rate",
    "both_acceptable_flash_rate",
    "both_acceptable_step5_rate",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_family_weights(families: list[str], rng: random.Random, draws: int) -> Counter[str]:
    return Counter(rng.choice(families) for _ in range(draws))


def _validate_resamples(resamples: int) -> None:
    if not isinstance(resamples, int) or isinstance(resamples, bool) or resamples <= 0:
        raise ValueError("resamples must be a positive integer")


def resample_family_weights(families: list[str], resamples: int, seed: int) -> list[Counter[str]]:
    _validate_resamples(resamples)
    rng = random.Random(seed)
    return [sample_family_weights(families, rng, len(families)) for _ in range(resamples)]


def _eligible(case: dict[str, Any], metric: str) -> bool:
    acceptable = case["acceptable_models"]
    if metric == "step5_preferred_to_flash_rate":
        return case["preferred_model"] == STEP
    if metric == "unsafe_downgrade_rate":
        return acceptable == [STEP]
    if metric == "over_routing_rate":
        return acceptable == [FLASH]
    if metric == "easy_over_routing_rate":
        return acceptable == [FLASH] and case["difficulty"] == "easy"
    if metric in {"both_acceptable_flash_rate", "both_acceptable_step5_rate"}:
        return len(acceptable) == 2 and set(acceptable) == MODELS
    return True


def _selected(case: dict[str, Any], row: dict[str, Any], metric: str) -> int:
    model = row["selected_model"]
    if metric == "preferred_agreement":
        return int(model == case["preferred_model"])
    if metric == "acceptable_rate":
        return int(model in case["acceptable_models"])
    if metric == "flash_rate":
        return int(model == FLASH)
    if metric == "step5_rate":
        return int(model == STEP)
    if metric in {"step5_preferred_to_flash_rate", "unsafe_downgrade_rate", "both_acceptable_flash_rate"}:
        return int(model == FLASH)
    return int(model == STEP)


def _valid_row(row: dict[str, Any] | None) -> bool:
    if row is None or row.get("status") != "ok":
        return False
    model = row.get("selected_model")
    return isinstance(model, str) and model in MODELS


def _sample_kind(row: dict[str, Any] | None) -> str:
    if row is None:
        return "missing"
    if row.get("status") == "unavailable":
        return "unavailable"
    return "valid" if _valid_row(row) else "failed"


def sample_counts(
    cases: list[dict[str, Any]],
    by: dict[tuple[str, str], dict[str, Any]],
    strategy: str,
) -> dict[str, int]:
    counts = {"missing": 0, "failed": 0, "unavailable": 0, "valid": 0}
    for case in cases:
        counts[_sample_kind(by.get((strategy, case["id"])))] += 1
    return counts


def _paired_sample_counts(
    cases: list[dict[str, Any]],
    by: dict[tuple[str, str], dict[str, Any]],
    left: str,
    right: str,
) -> dict[str, int]:
    counts = {"missing": 0, "failed": 0, "unavailable": 0, "valid": 0}
    for case in cases:
        left_kind = _sample_kind(by.get((left, case["id"])))
        right_kind = _sample_kind(by.get((right, case["id"])))
        if "missing" in (left_kind, right_kind):
            kind = "missing"
        elif "unavailable" in (left_kind, right_kind):
            kind = "unavailable"
        elif "failed" in (left_kind, right_kind):
            kind = "failed"
        else:
            kind = "valid"
        counts[kind] += 1
    return counts


def weighted_rate(
    cases: list[dict[str, Any]],
    by: dict[tuple[str, str], dict[str, Any]],
    strategy: str,
    metric: str,
    weights: Counter[str],
) -> float | None:
    numerator = 0
    denominator = 0
    for case in cases:
        if not _eligible(case, metric):
            continue
        weight = weights.get(case["family_id"], 0)
        if not weight:
            continue
        row = by.get((strategy, case["id"]))
        if not _valid_row(row):
            continue
        denominator += weight
        numerator += weight * _selected(case, row, metric)
    return numerator / denominator if denominator else None


def weighted_counts(
    cases: list[dict[str, Any]],
    by: dict[tuple[str, str], dict[str, Any]],
    strategy: str,
    metric: str,
    weights: Counter[str],
) -> tuple[int, int]:
    numerator = 0
    denominator = 0
    for case in cases:
        if not _eligible(case, metric):
            continue
        weight = weights.get(case["family_id"], 0)
        if not weight:
            continue
        row = by.get((strategy, case["id"]))
        if not _valid_row(row):
            continue
        denominator += weight
        numerator += weight * _selected(case, row, metric)
    return numerator, denominator


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float] | None:
    if trials <= 0:
        return None
    p = successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    margin = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def _percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _weighted_paired_counts(
    pairs: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]],
    metric: str,
    weights: Counter[str],
) -> tuple[int, int, int]:
    left_numerator = 0
    right_numerator = 0
    denominator = 0
    for case, left_row, right_row in pairs:
        weight = weights.get(case["family_id"], 0)
        if not weight:
            continue
        denominator += weight
        left_numerator += weight * _selected(case, left_row, metric)
        right_numerator += weight * _selected(case, right_row, metric)
    return left_numerator, right_numerator, denominator


def bootstrap_metric(
    cases: list[dict[str, Any]],
    by: dict[tuple[str, str], dict[str, Any]],
    left: str,
    right: str,
    metric: str,
    families: list[str],
    resamples: int,
    seed: int,
    weights_sequence: list[Counter[str]] | None = None,
) -> dict[str, Any]:
    _validate_resamples(resamples)
    valid_pairs = []
    for case in cases:
        left_row = by.get((left, case["id"]))
        right_row = by.get((right, case["id"]))
        if _valid_row(left_row) and _valid_row(right_row):
            valid_pairs.append((case, left_row, right_row))
    metric_pairs = [(case, left_row, right_row) for case, left_row, right_row in valid_pairs
                    if _eligible(case, metric)]

    differences: list[float] = []
    skipped = 0
    if weights_sequence is None:
        weights_sequence = resample_family_weights(families, resamples, seed)
    for weights in weights_sequence:
        left_numerator, right_numerator, denominator = _weighted_paired_counts(metric_pairs, metric, weights)
        if not denominator:
            skipped += 1
            continue
        left_rate = left_numerator / denominator
        right_rate = right_numerator / denominator
        differences.append(left_rate - right_rate)
    all_weights = Counter({family: 1 for family in families})
    left_numerator, right_numerator, denominator = _weighted_paired_counts(metric_pairs, metric, all_weights)
    left_rate = left_numerator / denominator if denominator else None
    right_rate = right_numerator / denominator if denominator else None
    return {
        "difference": left_rate - right_rate if left_rate is not None and right_rate is not None else None,
        "ci95_low": _percentile(differences, 0.025),
        "ci95_high": _percentile(differences, 0.975),
        "method": "paired_family_cluster_bootstrap_with_replacement",
        "resamples": resamples,
        "valid_resamples": len(differences),
        "skipped_zero_denominator": skipped,
        "seed": seed,
        "family_count": len(families),
        "case_count": len(cases),
        "paired_case_count": len(valid_pairs),
        "metric_case_count": len(metric_pairs),
        "sample_counts": {
            "left": sample_counts(cases, by, left),
            "right": sample_counts(cases, by, right),
            "paired": _paired_sample_counts(cases, by, left, right),
        },
        "implementation": "scripts/bootstrap_semantic_metrics.py",
        "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "shared_resampling_indices_across_strategies_and_metrics": True,
        "repeat_handling": "One prediction per case; technical repeats are not independent samples.",
    }


def load_inputs(dataset_path: Path, predictions_path: Path, split: str) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]], list[str]]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = [case for case in dataset["cases"] if case["split"] == split]
    predictions = [
        json.loads(line)
        for line in predictions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by = {}
    for row in predictions:
        key = (row["strategy"], row["case"]["id"])
        if key in by:
            raise ValueError(f"duplicate prediction for strategy/case_id: {key!r}")
        by[key] = row
    families = sorted({case["family_id"] for case in cases})
    return cases, by, families


def parse_pairs(value: str) -> list[tuple[str, str]]:
    pairs = []
    for item in value.split(","):
        left, right = item.split(":", 1)
        pairs.append((left.strip(), right.strip()))
    return pairs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paired family-cluster bootstrap for semantic routing metrics")
    parser.add_argument("--dataset", type=Path, default=ROOT / "tests/fixtures/semantic_routing/cases.json")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["development", "test"], default="test")
    parser.add_argument("--pairs", default="R2:R3,R2:R4,R3:R4")
    parser.add_argument("--resamples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args(argv)
    _validate_resamples(args.resamples)
    cases, by, families = load_inputs(args.dataset, args.predictions, args.split)
    weights_sequence = resample_family_weights(families, args.resamples, args.seed)
    results = {}
    for left, right in parse_pairs(args.pairs):
        for metric in METRICS:
            results[f"{left}_vs_{right}_{metric}"] = bootstrap_metric(
                cases, by, left, right, metric, families, args.resamples, args.seed,
                weights_sequence=weights_sequence,
            )
    reference_intervals = {}
    all_weights = Counter({family: 1 for family in families})
    pairs = parse_pairs(args.pairs)
    strategies = sorted(
        {row["strategy"] for row in by.values()}
        | {strategy for pair in pairs for strategy in pair}
    )
    for strategy in strategies:
        numerator, denominator = weighted_counts(cases, by, strategy, "unsafe_downgrade_rate", all_weights)
        reference_intervals[strategy] = {
            "numerator": numerator,
            "denominator": denominator,
            "point_rate": numerator / denominator if denominator else None,
            "wilson_95": wilson_interval(numerator, denominator),
            "sample_counts": sample_counts(cases, by, strategy),
            "wilson_assumption": "Independent Bernoulli trials; descriptive reference only because cases are family-correlated and synthetic.",
        }
    payload = {
        "metadata": {
            "dataset": str(args.dataset),
            "dataset_sha256": sha256_file(args.dataset),
            "predictions": str(args.predictions),
            "predictions_sha256": sha256_file(args.predictions),
            "split": args.split,
            "case_count": len(cases),
            "family_count": len(families),
            "resamples": args.resamples,
            "seed": args.seed,
            "pairs": pairs,
            "metrics": list(METRICS),
            "shared_resampling_indices_across_strategies_and_metrics": True,
            "repeat_handling": "One prediction per case; technical repeats are not independent samples.",
            "single_strategy_reference_intervals": reference_intervals,
        },
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "results": len(results), "resamples": args.resamples, "seed": args.seed}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
