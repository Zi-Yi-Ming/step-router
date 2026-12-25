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


def resample_family_weights(families: list[str], resamples: int, seed: int) -> list[Counter[str]]:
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
        row = by[(strategy, case["id"])]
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
        row = by[(strategy, case["id"])]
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
    differences: list[float] = []
    skipped = 0
    weights_sequence = weights_sequence or resample_family_weights(families, resamples, seed)
    for weights in weights_sequence:
        left_rate = weighted_rate(cases, by, left, metric, weights)
        right_rate = weighted_rate(cases, by, right, metric, weights)
        if left_rate is None or right_rate is None:
            skipped += 1
            continue
        differences.append(left_rate - right_rate)
    all_weights = Counter({family: 1 for family in families})
    left_rate = weighted_rate(cases, by, left, metric, all_weights)
    right_rate = weighted_rate(cases, by, right, metric, all_weights)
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
    by = {(row["strategy"], row["case"]["id"]): row for row in predictions}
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
    for strategy in sorted({row["strategy"] for row in by.values()}):
        numerator, denominator = weighted_counts(cases, by, strategy, "unsafe_downgrade_rate", all_weights)
        reference_intervals[strategy] = {
            "numerator": numerator,
            "denominator": denominator,
            "point_rate": numerator / denominator if denominator else None,
            "wilson_95": wilson_interval(numerator, denominator),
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
            "pairs": parse_pairs(args.pairs),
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
