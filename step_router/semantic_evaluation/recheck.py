"""Offline recheck of sanitized held-out semantic routing predictions."""

from __future__ import annotations

import hashlib
import json
from itertools import combinations
from pathlib import Path, PurePosixPath
from typing import Any

from scripts import bootstrap_semantic_metrics as bootstrap

from .metrics import _difficulty_metrics, _routing_metrics
from .routing import DIFFICULTIES, FLASH, MODELS, STEP

STRATEGIES = ("R0", "R1", "R2", "R3", "R4")
ALL_STRATEGIES = STRATEGIES + ("Native",)
BOOTSTRAP_METRICS = (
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
LAMBDAS = (1, 2, 3, 4, 5, 10, 20)
DEFAULT_RESAMPLES = 5000
DEFAULT_SEED = 20261225
DEFAULT_CASE_COUNT = 80
FIXTURE_PATH = "tests/fixtures/semantic_routing/heldout_decisions.json"
DATASET_PATH = "tests/fixtures/semantic_routing/cases.json"
EXPECTED_FIXTURE_SHA256 = "c5b9ab01217d792d4fbf813f85456be39ed259c2f0ccbdeeb51d01a685bf96df"
EXPECTED_SOURCES = {
    "dataset": "e8fb09100fe02f4b40266e1a0b8e6c520b361be44e15702ee96ce304379a87d7",
    "r2": "7f93de1f3c1ba42ab7c6f5a1f0be3ca8cf65fd0018db0e371cc9f5305642e700",
    "predictions": "87dd8b23418e6d92d9fe2dfa013420aee72d6e47fd7826c2ee19277385759d48",
    "native": "60119c07a02aeea510f9f204c40a21a682308416f422ab474229204376584589",
    "kai": "3714944ea85e9a83ae162b183c2b4f863c3c0cb96dec38cf52c8d75dc616a847",
}
EXPECTED_POLICY = {
    "revision": "phase-4c-1-v1.1",
    "sha256": "2f5f1518adfc2a9ab2025f896b74dc839525012dfb4f32a8ddb586b437f1162a",
    "model": {
        "id": "vllm-sr/Decision-2.0-Kai-0.6B",
        "revision": "cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764",
        "model_sha256": "bb806f31a14d4532a1b5e00984442128f47f46cbbc68e57e7623327c81cfb983",
    },
    "dataset_version": "semantic-routing-synthetic-v1",
}
TOP_LEVEL_FIELDS = {
    "schema_version", "dataset_version", "dataset_sha256", "model", "policy", "sources",
    "repeat_handling", "record_kind", "statement", "records",
}
RECORD_FIELDS = {
    "case_id", "entry", "explicit_model", "r2_model", "r3_model", "r4_model",
    "native_model", "kai_predicted_difficulty", "r2_decision", "native_decision",
    "r4_protection_reason",
}
REQUIRED_RECORD_FIELDS = RECORD_FIELDS - {"r2_decision", "native_decision", "r4_protection_reason"}
PROTECTION_REASONS = {
    "semantic_difficulty_mapping", "protected_explicit_model", "protected_requires_history",
    "protected_active_tool_loop",
}


class RecheckError(ValueError):
    """Raised when the two recheck inputs fail validation."""


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _load_json(path: Path, label: str) -> tuple[Any, str]:
    try:
        value = path.read_bytes()
    except OSError as exc:
        raise RecheckError(f"cannot read {label}: {exc}") from exc
    try:
        parsed = json.loads(value.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RecheckError(f"invalid {label} JSON: {exc}") from exc
    return parsed, _sha256(value)


def _valid_hash(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _validate_policy(fixture: dict[str, Any], expected: dict[str, Any]) -> None:
    policy = fixture.get("policy")
    if not isinstance(policy, dict):
        raise RecheckError("fixture.policy must be an object")
    expected_fields = {
        "path": "config/semantic-routing-policy.json",
        "revision": expected["revision"],
        "sha256": expected["sha256"],
        "dataset_version": expected["dataset_version"],
        "model": expected["model"],
        "r3_mapping": {"easy": FLASH, "medium": STEP, "hard": STEP},
        "r4_mode": "protect_only",
        "r4_protected_fields": ["explicit_model", "requires_history", "active_tool_loop"],
    }
    if policy != expected_fields:
        raise RecheckError("fixture policy binding mismatch")
    if fixture.get("model") != expected["model"]:
        raise RecheckError("fixture model binding mismatch")


def _validate_sources(fixture: dict[str, Any], expected: dict[str, str]) -> None:
    sources = fixture.get("sources")
    if not isinstance(sources, dict) or set(sources) != set(expected):
        raise RecheckError("fixture source set mismatch")
    for name, source in sources.items():
        if not isinstance(source, dict) or set(source) != {"path", "sha256"}:
            raise RecheckError(f"fixture source {name} must contain only path and sha256")
        path = source["path"]
        if not isinstance(path, str) or not path or "\\" in path:
            raise RecheckError(f"fixture source {name} path must be a relative POSIX path")
        posix = PurePosixPath(path)
        if posix.is_absolute() or ".." in posix.parts or ":" in path:
            raise RecheckError(f"fixture source {name} path must be repository-relative")
        if source["sha256"] != expected[name] or not _valid_hash(source["sha256"]):
            raise RecheckError(f"fixture source hash mismatch for {name}")


def _validate_dataset(dataset: Any, fixture: dict[str, Any], expected_case_count: int) -> list[dict[str, Any]]:
    if not isinstance(dataset, dict) or not isinstance(dataset.get("cases"), list):
        raise RecheckError("dataset must contain a cases list")
    if dataset.get("dataset_version") != fixture.get("dataset_version"):
        raise RecheckError("dataset version mismatch")
    seen = set()
    test_cases = []
    for case in dataset["cases"]:
        if not isinstance(case, dict):
            raise RecheckError("dataset case must be an object")
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id or case_id in seen:
            raise RecheckError("dataset contains a missing or duplicate case id")
        seen.add(case_id)
        if case.get("split") == "test":
            test_cases.append(case)
    if len(test_cases) != expected_case_count:
        raise RecheckError(f"expected {expected_case_count} held-out test cases")
    return test_cases


def _validate_records(fixture: dict[str, Any], cases: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    if set(fixture) != TOP_LEVEL_FIELDS:
        raise RecheckError("fixture top-level fields do not match the sanitized schema")
    if fixture.get("schema_version") != 1:
        raise RecheckError("unsupported fixture schema_version")
    if fixture.get("record_kind") != "predictions_not_ground_truth":
        raise RecheckError("fixture must explicitly identify records as predictions, not ground truth")
    statement = fixture.get("statement")
    if not isinstance(statement, str) or "not ground truth" not in statement:
        raise RecheckError("fixture prediction/ground-truth statement is missing")
    repeat_handling = fixture.get("repeat_handling")
    if not isinstance(repeat_handling, str) or "not independent" not in repeat_handling:
        raise RecheckError("fixture repeat-handling statement is missing")
    records = fixture.get("records")
    if not isinstance(records, list):
        raise RecheckError("fixture.records must be a list")
    case_by_id = {case["id"]: case for case in cases}
    indexed = {}
    for record in records:
        if not isinstance(record, dict) or set(record) not in (RECORD_FIELDS, REQUIRED_RECORD_FIELDS):
            raise RecheckError("fixture record contains missing or forbidden fields")
        case_id = record.get("case_id")
        if not isinstance(case_id, str) or case_id not in case_by_id:
            raise RecheckError(f"fixture contains unknown case id {case_id!r}")
        if case_id in indexed:
            raise RecheckError(f"fixture contains duplicate case id {case_id}")
        case = case_by_id[case_id]
        explicit_model = case.get("explicit_model")
        expected_entry = "explicit" if explicit_model is not None else "automatic"
        if record.get("entry") != expected_entry or record.get("explicit_model") != explicit_model:
            raise RecheckError(f"fixture entry/explicit binding mismatch for {case_id}")
        for key in ("r2_model", "r3_model", "r4_model", "native_model"):
            if record.get(key) not in MODELS:
                raise RecheckError(f"fixture {key} is invalid for {case_id}")
        difficulty = record.get("kai_predicted_difficulty")
        if difficulty not in DIFFICULTIES:
            raise RecheckError(f"fixture difficulty is invalid for {case_id}")
        expected_r3 = FLASH if difficulty == "easy" else STEP
        if record["r3_model"] != expected_r3:
            raise RecheckError(f"fixture R3 route is inconsistent for {case_id}")
        if explicit_model is not None:
            expected_r4 = explicit_model
            reason = "protected_explicit_model"
        elif case.get("requires_history"):
            expected_r4 = STEP
            reason = "protected_requires_history"
        elif case.get("active_tool_loop"):
            expected_r4 = STEP
            reason = "protected_active_tool_loop"
        else:
            expected_r4 = expected_r3
            reason = "semantic_difficulty_mapping"
        if record["r4_model"] != expected_r4:
            raise RecheckError(f"fixture R4 route is inconsistent for {case_id}")
        if record.get("r4_protection_reason") != reason:
            raise RecheckError(f"fixture R4 protection reason is inconsistent for {case_id}")
        if explicit_model is not None and (record["r2_model"] != explicit_model or record["native_model"] != explicit_model):
            raise RecheckError(f"fixture explicit-entry route is inconsistent for {case_id}")
        for key in ("r2_decision", "native_decision"):
            if key in record and record[key] is not None and not isinstance(record[key], str):
                raise RecheckError(f"fixture {key} is invalid for {case_id}")
        indexed[case_id] = record
    missing = sorted(set(case_by_id) - set(indexed))
    if missing:
        raise RecheckError(f"fixture is missing case ids: {', '.join(missing)}")
    return indexed


def _prediction_rows(cases: list[dict[str, Any]], records: dict[str, dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    by = {}
    for case in cases:
        case_id = case["id"]
        record = records[case_id]
        selected = {
            "R0": STEP,
            "R1": FLASH,
            "R2": record["r2_model"],
            "R3": record["r3_model"],
            "R4": record["r4_model"],
            "Native": record["native_model"],
        }
        for strategy in ALL_STRATEGIES:
            by[(strategy, case_id)] = {
                "case": case,
                "strategy": strategy,
                "status": "ok",
                "selected_model": selected[strategy],
                "semantic_difficulty": record["kai_predicted_difficulty"] if strategy == "R3" else None,
            }
    return by


def _public_routing_metrics(cases: list[dict[str, Any]], by: dict[tuple[str, str], dict[str, Any]],
                            strategy: str) -> dict[str, Any]:
    rows = [by[(strategy, case["id"])] for case in cases]
    routing = _routing_metrics(cases, rows)
    return {
        "sample_count": routing["sample_count"],
        "preferred_agreement": routing["preferred_agreement"],
        "acceptable_rate": routing["acceptable"],
        "step5_preferred_to_flash_rate": routing["step5_preferred_to_flash_rate"],
        "unsafe_downgrade_rate": routing["unsafe_downgrade_rate"],
        "over_routing_rate": routing["over_routing_rate"],
        "easy_over_routing_rate": routing["easy_over_routing_rate"],
        "both_acceptable_selection": routing["both_acceptable_selection"],
        "flash_rate": routing["flash"],
        "step5_rate": routing["step5"],
    }


def _scope_metrics(cases: list[dict[str, Any]], by: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    return {
        "case_count": len(cases),
        "strategies": {
            strategy: _public_routing_metrics(cases, by, strategy)
            for strategy in ALL_STRATEGIES
        },
    }


def compute_lambda_sensitivity(cases: list[dict[str, Any]], by: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    counts = {}
    for strategy in ALL_STRATEGIES:
        over_ids = []
        unsafe_ids = []
        for case in cases:
            model = by[(strategy, case["id"])]["selected_model"]
            if case["acceptable_models"] == [FLASH] and model == STEP:
                over_ids.append(case["id"])
            if case["acceptable_models"] == [STEP] and model == FLASH:
                unsafe_ids.append(case["id"])
        counts[strategy] = {
            "over_routing_count": len(over_ids),
            "unsafe_downgrade_count": len(unsafe_ids),
            "over_routing_case_ids": over_ids,
            "unsafe_downgrade_case_ids": unsafe_ids,
            "loss_formula": (
                f"{len(unsafe_ids)} * lambda" if not over_ids
                else str(len(over_ids)) if not unsafe_ids
                else f"{len(over_ids)} + {len(unsafe_ids)} * lambda"
            ),
        }
    results = []
    for lam in LAMBDAS:
        losses = {
            strategy: counts[strategy]["over_routing_count"] + lam * counts[strategy]["unsafe_downgrade_count"]
            for strategy in ALL_STRATEGIES
        }
        ordered_losses = sorted(set(losses.values()))
        ranks = {
            strategy: 1 + sum(value < losses[strategy] for value in losses.values())
            for strategy in ALL_STRATEGIES
        }
        best = [strategy for strategy in ALL_STRATEGIES if losses[strategy] == losses[min(losses, key=losses.get)]]
        best.sort(key=lambda strategy: (strategy != "Native", ALL_STRATEGIES.index(strategy)))
        result = {
            "lambda": lam,
            "losses": losses,
            "ranks": ranks,
            "best_strategies": best,
        }
        ties = []
        for loss in ordered_losses:
            tied = [strategy for strategy in ALL_STRATEGIES if losses[strategy] == loss]
            if len(tied) > 1:
                tied.sort(key=lambda strategy: (strategy != "Native", ALL_STRATEGIES.index(strategy)))
                ties.append({"loss": loss, "rank": ranks[tied[0]], "strategies": tied})
        if ties:
            result["ties"] = ties
        results.append(result)
    return {
        "formula": "L = over_routing_count + lambda * unsafe_downgrade_count",
        "lambda_interpretation": (
            "lambda is an arbitrary relative error cost for offline sensitivity analysis; it is not an API price, "
            "monetary cost, production weight, or recommended operating value."
        ),
        "definitions": {
            "over_routing": "acceptable_models is exactly [step-3.7-flash] and selected_model is step-5.",
            "unsafe_downgrade": "acceptable_models is exactly [step-5] and selected_model is step-3.7-flash.",
            "excluded_from_strict_unsafe": "Both-acceptable cases are excluded even when preferred_model is step-5.",
            "ranking": "Competition ranking by ascending loss; tied strategies share the best occupied rank.",
        },
        "lambda_values": list(LAMBDAS),
        "counts": counts,
        "results": results,
    }


def compute_route_agreement(cases: list[dict[str, Any]], by: dict[tuple[str, str], dict[str, Any]],
                            *, automatic_only: bool = False) -> dict[str, Any]:
    selected_cases = [case for case in cases if not automatic_only or case.get("explicit_model") is None]
    mismatches = [
        case["id"] for case in selected_cases
        if by[("R3", case["id"])]["selected_model"] != by[("Native", case["id"])]["selected_model"]
    ]
    count = len(selected_cases)
    return {
        "cases": count,
        "exact_agreement": count - len(mismatches),
        "agreement_rate": (count - len(mismatches)) / count if count else None,
        "mismatch_count": len(mismatches),
        "mismatch_case_ids": mismatches,
    }


def _family_bootstrap(cases: list[dict[str, Any]], by: dict[tuple[str, str], dict[str, Any]],
                      scope: str, resamples: int, seed: int) -> dict[str, Any]:
    families = sorted({case["family_id"] for case in cases})
    weights_sequence = bootstrap.resample_family_weights(families, resamples, seed)
    results = {}
    for left, right in combinations(ALL_STRATEGIES, 2):
        for metric in BOOTSTRAP_METRICS:
            key = f"{left}_vs_{right}_{metric}"
            results[key] = bootstrap.bootstrap_metric(
                cases, by, left, right, metric, families, resamples, seed,
                weights_sequence=weights_sequence,
            )
    return {
        "metadata": {
            "scope": scope,
            "case_count": len(cases),
            "family_count": len(families),
            "resamples": resamples,
            "seed": seed,
            "metrics": list(BOOTSTRAP_METRICS),
            "pairs": [list(pair) for pair in combinations(ALL_STRATEGIES, 2)],
            "shared_resampling_indices_across_strategies_and_metrics": True,
            "repeat_handling": "One prediction per case; technical repeats are not independent samples.",
            "implementation": "scripts/bootstrap_semantic_metrics.py",
            "sha256": hashlib.sha256(Path(bootstrap.__file__).read_bytes()).hexdigest(),
        },
        "results": results,
    }


def build_report(
    dataset_path: str | Path,
    fixture_path: str | Path,
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    expected_fixture_sha256: str = EXPECTED_FIXTURE_SHA256,
    expected_sources: dict[str, str] | None = None,
    expected_policy: dict[str, Any] | None = None,
    expected_case_count: int = DEFAULT_CASE_COUNT,
) -> dict[str, Any]:
    """Load only the dataset and sanitized fixture, then recompute offline metrics."""
    if not isinstance(resamples, int) or isinstance(resamples, bool) or resamples <= 0:
        raise RecheckError("resamples must be a positive integer")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise RecheckError("seed must be an integer")
    expected_sources = EXPECTED_SOURCES if expected_sources is None else expected_sources
    expected_policy = EXPECTED_POLICY if expected_policy is None else expected_policy
    dataset, dataset_hash = _load_json(Path(dataset_path), "dataset")
    fixture, fixture_hash = _load_json(Path(fixture_path), "heldout fixture")
    if fixture_hash != expected_fixture_sha256:
        raise RecheckError(
            f"fixture hash mismatch: expected {expected_fixture_sha256}, got {fixture_hash}"
        )
    if not isinstance(fixture, dict):
        raise RecheckError("heldout fixture must be a JSON object")
    if fixture.get("dataset_sha256") != dataset_hash:
        raise RecheckError("fixture/dataset hash mismatch")
    if dataset_hash != expected_sources.get("dataset"):
        raise RecheckError("dataset source hash mismatch")
    _validate_policy(fixture, expected_policy)
    _validate_sources(fixture, expected_sources)
    cases = _validate_dataset(dataset, fixture, expected_case_count)
    records = _validate_records(fixture, cases)
    by = _prediction_rows(cases, records)
    automatic_cases = [case for case in cases if case.get("explicit_model") is None]
    r3_rows = [by[("R3", case["id"])] for case in cases]
    difficulty = _difficulty_metrics(r3_rows, "classifier")
    predicted_distribution = {label: 0 for label in DIFFICULTIES}
    for row in r3_rows:
        predicted_distribution[row["semantic_difficulty"]] += 1
    difficulty["predicted_distribution"] = predicted_distribution
    agreement = {
        "overall": compute_route_agreement(cases, by),
        "automatic_only": compute_route_agreement(cases, by, automatic_only=True),
        "definition": "Equality of normalized final selected_model only.",
        "interpretation": (
            "Automatic-only agreement is final-route agreement (76/76 for the delivered 80-case fixture), "
            "not classification accuracy or proof of identical preprocessing. It does not assert equal "
            "difficulty labels, probabilities, decision names, rule paths, or preprocessing."
        ),
    }
    return {
        "schema_version": 1,
        "provenance": {
            "inputs_loaded": [DATASET_PATH, FIXTURE_PATH],
            "dataset_version": fixture["dataset_version"],
            "dataset_sha256": dataset_hash,
            "fixture_sha256": fixture_hash,
            "model": fixture["model"],
            "policy": fixture["policy"],
            "source_observations": fixture["sources"],
            "record_kind": fixture["record_kind"],
            "repeat_handling": fixture["repeat_handling"],
            "boundary": (
                "This is an offline recheck of recorded predictions only. It does not execute models or real "
                "forward passes. Performance and real forward-pass behavior require rerunning experiments."
            ),
        },
        "overall": _scope_metrics(cases, by),
        "automatic_only": _scope_metrics(automatic_cases, by),
        "r3_difficulty": difficulty,
        "family_bootstrap": {
            "overall": _family_bootstrap(cases, by, "overall", resamples, seed),
            "automatic_only": _family_bootstrap(automatic_cases, by, "automatic_only", resamples, seed),
        },
        "lambda_sensitivity": compute_lambda_sensitivity(cases, by),
        "r3_native_agreement": agreement,
    }
