"""Read-only paired comparison of supplied Kai, Vela, and Pico observations."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import Any

from scripts import bootstrap_semantic_metrics as bootstrap
from step_router.semantic_evaluation.evaluator import select_cases, validate_dataset
from step_router.semantic_evaluation.metrics import _latency_metrics, summarize_strategy
from step_router.semantic_evaluation.routing import FLASH, MODELS, STEP, EvaluationError, is_number, route_case

CONTROL_NAMES = (
    "r2_native_rules",
    "kai_standalone",
    "kai_native_semantic_router",
    "vela_standalone",
    "vela_native_semantic_router",
    "pico_standalone",
    "pico_native_semantic_router",
)
FIVE_CONTROL_NAMES = CONTROL_NAMES[:5]
STANDALONE_MODELS = ("kai", "vela", "pico")
BOOTSTRAP_PAIRS = (
    ("kai_standalone", "vela_standalone"),
    ("kai_native_semantic_router", "vela_native_semantic_router"),
    ("kai_native_semantic_router", "r2_native_rules"),
    ("vela_native_semantic_router", "r2_native_rules"),
    ("kai_standalone", "kai_native_semantic_router"),
    ("vela_standalone", "vela_native_semantic_router"),
    ("kai_standalone", "pico_standalone"),
    ("pico_standalone", "vela_standalone"),
    ("kai_native_semantic_router", "pico_native_semantic_router"),
    ("pico_native_semantic_router", "vela_native_semantic_router"),
    ("pico_native_semantic_router", "r2_native_rules"),
    ("pico_standalone", "pico_native_semantic_router"),
)
CASE_METADATA_FIELDS = (
    "id", "family_id", "language", "category", "difficulty", "preferred_model",
    "acceptable_models", "requires_history", "active_tool_loop", "split", "tags",
    "explicit_model", "source",
)

RecordInput = Sequence[dict[str, Any]] | Mapping[str, dict[str, Any]] | dict[str, Any]


def _select_dataset(dataset: Any, split: str, automatic_only: bool) -> tuple[list[dict[str, Any]], int]:
    if isinstance(dataset, list):
        value: dict[str, Any] = {
            "schema_version": 1,
            "dataset_version": "comparison-input",
            "source": "comparison-input",
            "seed": 0,
            "cases": dataset,
        }
    elif isinstance(dataset, dict) and "cases" in dataset:
        value = dict(dataset)
        value.setdefault("schema_version", 1)
        value.setdefault("dataset_version", "comparison-input")
        value.setdefault("source", "comparison-input")
        value.setdefault("seed", 0)
    else:
        raise EvaluationError("dataset must be a case list or an object containing cases")
    validate_dataset(value)
    cases = select_cases(value, split)
    excluded_explicit = 0
    if automatic_only:
        retained = []
        for case in cases:
            if case.get("explicit_model") is None:
                retained.append(case)
            else:
                excluded_explicit += 1
        cases = retained
    if not cases:
        raise EvaluationError(f"no cases selected for split={split!r}, automatic_only={automatic_only}")
    return cases, excluded_explicit


def _record_rows(records: RecordInput, label: str) -> list[dict[str, Any]]:
    if isinstance(records, Mapping):
        if isinstance(records.get("records"), list):
            rows = list(records["records"])
        elif any(key in records for key in ("id", "case_id", "case")):
            rows = [dict(records)]
        else:
            rows = []
            for case_id, record in records.items():
                if not isinstance(record, dict):
                    raise EvaluationError(f"{label}: mapping values must be objects")
                row = dict(record)
                row.setdefault("id", case_id)
                rows.append(row)
    elif isinstance(records, Sequence) and not isinstance(records, (str, bytes)):
        rows = list(records)
    else:
        raise EvaluationError(f"{label} must be a list, id mapping, or object containing records")
    if any(not isinstance(row, dict) for row in rows):
        raise EvaluationError(f"{label}: every record must be an object")
    return rows


def _record_id(row: dict[str, Any], label: str, index: int) -> str:
    nested = row.get("case")
    value = row.get("id", row.get("case_id"))
    if value is None and isinstance(nested, dict):
        value = nested.get("id")
    if not isinstance(value, str) or not value.strip():
        raise EvaluationError(f"{label}[{index}]: missing or invalid id")
    return value


def _index_records(
    records: RecordInput,
    *,
    label: str,
    expected_control: str,
    selected_ids: set[str],
    dataset_ids: set[str],
) -> dict[tuple[str, int], dict[str, Any]]:
    rows = _record_rows(records, label)
    tagged = [row for row in rows if row.get("control") is not None]
    if tagged and len(tagged) != len(rows):
        raise EvaluationError(f"{label}: cannot mix control-tagged and untagged records")
    if tagged:
        rows = [row for row in tagged if row.get("control") == expected_control]
    indexed: dict[tuple[str, int], dict[str, Any]] = {}
    for index, original in enumerate(rows):
        row = dict(original)
        case_id = _record_id(row, label, index)
        if case_id not in dataset_ids:
            raise EvaluationError(f"{label}: unknown case id {case_id!r}")
        if case_id not in selected_ids:
            continue
        repeat_index = row.get("repeat_index")
        if type(repeat_index) is not int or repeat_index < 0:
            raise EvaluationError(f"{label} {case_id}: repeat_index must be a non-negative integer")
        key = (case_id, repeat_index)
        if key in indexed:
            raise EvaluationError(f"{label}: duplicate record for case/repeat_index {key!r}")
        row["id"] = case_id
        indexed[key] = row
    missing = sorted(selected_ids - {case_id for case_id, _ in indexed})
    if missing:
        raise EvaluationError(f"{label}: missing repeat_index=0 records for cases {missing}")
    return indexed


def _quality_records(
    indexed: dict[tuple[str, int], dict[str, Any]], cases: list[dict[str, Any]], label: str,
) -> list[dict[str, Any]]:
    missing = [case["id"] for case in cases if (case["id"], 0) not in indexed]
    if missing:
        raise EvaluationError(f"{label}: missing repeat_index=0 records for cases {missing}")
    return [indexed[(case["id"], 0)] for case in cases]


def _standalone_prediction(case: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    return route_case(case, "R3", decision=record)


def _native_prediction(case: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    return route_case(case, "R2", native=record)


def _summarize_control(
    control: str, cases: list[dict[str, Any]], predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    strategy = "R3" if control.endswith("_standalone") else "R2"
    summary = summarize_strategy(strategy, cases, predictions)
    routing = summary["model_routing"]
    summary.update({
        "preferred_accuracy": routing["preferred_agreement"],
        "acceptable_routing_rate": routing["acceptable"],
        "step5_preferred_to_flash_rate": routing["step5_preferred_to_flash_rate"],
        "unsafe_downgrade_rate": routing["unsafe_downgrade_rate"],
        "over_routing_rate": routing["over_routing_rate"],
        "easy_over_routing_rate": routing["easy_over_routing_rate"],
        "both_acceptable_selection": routing["both_acceptable_selection"],
        "flash_rate": routing["flash"],
        "quality_case_count": len(cases),
        "quality_family_count": len({case["family_id"] for case in cases}),
        "effective_case_count": routing["sample_count"],
        "effective_family_count": len({
            case["family_id"] for case, row in zip(cases, predictions) if row["status"] == "ok"
        }),
    })
    return summary


def _build_bootstrap(
    cases: list[dict[str, Any]], controls: dict[str, list[dict[str, Any]]],
    resamples: int, seed: int,
) -> dict[str, Any]:
    families = sorted({case["family_id"] for case in cases})
    weights_sequence = bootstrap.resample_family_weights(families, resamples, seed)
    by = {
        (control, row["case"]["id"]): row
        for control, predictions in controls.items()
        for row in predictions
    }
    results = {}
    for left, right in BOOTSTRAP_PAIRS:
        if left not in controls or right not in controls:
            continue
        paired_cases = [
            case for case in cases
            if bootstrap._valid_row(by.get((left, case["id"])))
            and bootstrap._valid_row(by.get((right, case["id"])))
        ]
        metrics = {}
        for metric in bootstrap.METRICS:
            result = bootstrap.bootstrap_metric(
                cases, by, left, right, metric, families, resamples, seed,
                weights_sequence=weights_sequence,
            )
            metric_cases = [case for case in paired_cases if bootstrap._eligible(case, metric)]
            result["paired_family_count"] = len({case["family_id"] for case in paired_cases})
            result["metric_family_count"] = len({case["family_id"] for case in metric_cases})
            metrics[metric] = result
        results[f"{left}_vs_{right}"] = metrics
    return results


def _migration(
    cases: list[dict[str, Any]], left: dict[str, dict[str, Any]], right: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    matrix = {model: {other: 0 for other in MODELS} for model in MODELS}
    paired_cases = []
    for case in cases:
        left_row = left.get(case["id"])
        right_row = right.get(case["id"])
        if (left_row and right_row and left_row["status"] == right_row["status"] == "ok"
                and left_row["selected_model"] in MODELS and right_row["selected_model"] in MODELS):
            matrix[left_row["selected_model"]][right_row["selected_model"]] += 1
            paired_cases.append(case)
    return {
        "model_order": list(MODELS),
        "matrix": matrix,
        "paired_case_count": len(paired_cases),
        "effective_family_count": len({case["family_id"] for case in paired_cases}),
        "excluded_case_count": len(cases) - len(paired_cases),
    }


def _transitions(
    cases: list[dict[str, Any]], left: dict[str, dict[str, Any]], right: dict[str, dict[str, Any]],
    left_name: str = "kai", right_name: str = "vela",
) -> dict[str, Any]:
    result: dict[str, Any] = {f"{left_name}_correct_{right_name}_wrong": [], f"{left_name}_wrong_{right_name}_correct": []}
    for case in cases:
        left_row = left.get(case["id"])
        right_row = right.get(case["id"])
        if not (left_row and right_row and left_row["status"] == right_row["status"] == "ok"):
            continue
        left_correct = left_row["selected_model"] == case["preferred_model"]
        right_correct = right_row["selected_model"] == case["preferred_model"]
        if left_correct == right_correct:
            continue
        row = {field: case[field] for field in CASE_METADATA_FIELDS}
        row.update({
            f"{left_name}_selected_model": left_row["selected_model"],
            f"{right_name}_selected_model": right_row["selected_model"],
            f"{left_name}_semantic_difficulty": left_row.get("semantic_difficulty"),
            f"{right_name}_semantic_difficulty": right_row.get("semantic_difficulty"),
            "transition": f"{left_row['selected_model']}->{right_row['selected_model']}",
        })
        result[f"{left_name}_correct_{right_name}_wrong" if left_correct else f"{left_name}_wrong_{right_name}_correct"].append(row)
    return result


def _scope_transitions(cases, by_case, models, native=False):
    suffix = "native_semantic_router" if native else "standalone"
    result = {}
    pairs = [("kai", "vela")]
    if "pico" in models:
        pairs.extend((("pico", "kai"), ("pico", "vela")))
    for left, right in pairs:
        result.update(_transitions(
            cases, by_case[f"{left}_{suffix}"], by_case[f"{right}_{suffix}"], left, right,
        ))
    return result


def _consensus(cases, by_case, models):
    suffix = "native_semantic_router"
    scopes = {}
    for scope, controls in (
        ("standalone", [f"{model}_standalone" for model in models]),
        ("native_semantic_router", [f"{model}_{suffix}" for model in models]),
    ):
        rows = []
        for case in cases:
            observations = {model: by_case[control].get(case["id"]) for model, control in zip(models, controls)}
            if any(not row or row["status"] != "ok" or row["selected_model"] not in MODELS for row in observations.values()):
                continue
            selected = {model: row["selected_model"] for model, row in observations.items()}
            correct = [model for model, row in observations.items() if row["selected_model"] == case["preferred_model"]]
            rows.append({
                "id": case["id"], "family_id": case["family_id"], "preferred_model": case["preferred_model"],
                "selected_models": selected, "correct_models": correct,
                "unanimous_route": len(set(selected.values())) == 1,
                "unanimous_correct": len(correct) == len(models),
                "route_disagreement": len(set(selected.values())) > 1,
                "correctness_disagreement": 0 < len(correct) < len(models),
            })
        scopes[scope] = {
            "models": list(models),
            "cases": rows,
            "summary": {
                "paired_case_count": len(rows),
                "unanimous_route_cases": sum(row["unanimous_route"] for row in rows),
                "route_disagreement_cases": sum(row["route_disagreement"] for row in rows),
                "unanimous_correct_cases": sum(row["unanimous_correct"] for row in rows),
                "unanimous_wrong_cases": sum(len(row["correct_models"]) == 0 for row in rows),
                "correctness_disagreement_cases": sum(row["correctness_disagreement"] for row in rows),
            },
        }
    return scopes


def _strict_unsafe_analysis(cases, by_case, models):
    eligible = [case for case in cases if case["acceptable_models"] == [STEP]]
    model_sets = {}
    for model in models:
        rows = by_case[f"{model}_standalone"]
        case_ids = [case["id"] for case in eligible if rows[case["id"]]["selected_model"] == FLASH]
        model_sets[model] = {"count": len(case_ids), "case_ids": case_ids}
    union = [case["id"] for case in eligible if any(case["id"] in model_sets[model]["case_ids"] for model in models)]
    return {
        "definition": "acceptable_models == [step-5] and selected_model == step-3.7-flash",
        "eligible_case_count": len(eligible),
        "models": model_sets,
        "union_case_ids": union,
    }


def _error_set_analysis(cases, by_case, models):
    result = {}
    for kind in ("preferred_mismatch", "unacceptable_route"):
        sets = {}
        for model in models:
            rows = by_case[f"{model}_standalone"]
            case_ids = []
            for case in cases:
                selected = rows[case["id"]]["selected_model"]
                error = selected != case["preferred_model"] if kind == "preferred_mismatch" else selected not in case["acceptable_models"]
                if error:
                    case_ids.append(case["id"])
            sets[model] = set(case_ids)
        ordered = [case["id"] for case in cases]
        result[kind] = {
            "totals": {model: len(sets[model]) for model in models},
            "all_three": [case_id for case_id in ordered if all(case_id in sets[model] for model in models)],
            "pairwise": {
                f"{left}_{right}": [case_id for case_id in ordered if case_id in sets[left] and case_id in sets[right]]
                for left, right in combinations(models, 2)
            },
            "unique": {
                model: [
                    case_id for case_id in ordered
                    if case_id in sets[model] and all(case_id not in sets[other] for other in models if other != model)
                ]
                for model in models
            },
        }
    return result


def _all_flash_composition(cases, by_case, models):
    selected = []
    for case in cases:
        if all(by_case[f"{model}_standalone"][case["id"]]["selected_model"] == FLASH for model in models):
            selected.append(case)
    composition = {"step5_only": 0, "flash_only": 0, "both": 0}
    for case in selected:
        if case["acceptable_models"] == [STEP]:
            composition["step5_only"] += 1
        elif case["acceptable_models"] == [FLASH]:
            composition["flash_only"] += 1
        else:
            composition["both"] += 1
    return {
        "case_ids": [case["id"] for case in selected],
        "case_count": len(selected),
        "acceptable_sets": composition,
    }


def _disagreement_analysis(cases, consensus):
    rows = [row for row in consensus["standalone"]["cases"] if row["route_disagreement"]]
    case_by_id = {case["id"]: case for case in cases}
    ordered_ids = [row["id"] for row in rows]
    return {
        "case_ids": ordered_ids,
        "case_count": len(rows),
        "by_category": dict(sorted(Counter(case_by_id[case_id]["category"] for case_id in ordered_ids).items())),
        "by_language": dict(sorted(Counter(case_by_id[case_id]["language"] for case_id in ordered_ids).items())),
        "by_difficulty": {label: sum(case_by_id[case_id]["difficulty"] == label for case_id in ordered_ids) for label in ("easy", "medium", "hard")},
    }


def _hard_analysis(cases, by_case, models):
    hard_cases = [case for case in cases if case["difficulty"] == "hard"]
    result = {}
    for model in models:
        rows = by_case[f"{model}_standalone"]
        predicted = {label: 0 for label in ("easy", "medium", "hard")}
        preferred_errors = []
        unacceptable = []
        unknown_difficulty = 0
        for case in hard_cases:
            row = rows[case["id"]]
            if row.get("semantic_difficulty") in predicted:
                predicted[row["semantic_difficulty"]] += 1
            else:
                unknown_difficulty += 1
            if row["selected_model"] != case["preferred_model"]:
                preferred_errors.append(case["id"])
            if row["selected_model"] not in case["acceptable_models"]:
                unacceptable.append(case["id"])
        result[model] = {
            "hard_case_count": len(hard_cases),
            "predicted_difficulty": predicted,
            "unknown_difficulty": unknown_difficulty,
            "preferred_error_case_ids": preferred_errors,
            "unacceptable_route_case_ids": unacceptable,
        }
    return result


def _r2_complementarity(cases, by_case, models):
    r2 = by_case["r2_native_rules"]
    strict = {}
    over_correction = {}
    r2_over_cases = [
        case for case in cases
        if case["acceptable_models"] == [FLASH] and r2[case["id"]]["selected_model"] == STEP
    ]
    for model in models:
        rows = by_case[f"{model}_standalone"]
        unsafe_cases = [
            case for case in cases
            if case["acceptable_models"] == [STEP] and rows[case["id"]]["selected_model"] == FLASH
        ]
        covered = [case["id"] for case in unsafe_cases if r2[case["id"]]["selected_model"] == STEP]
        missed = [case["id"] for case in unsafe_cases if r2[case["id"]]["selected_model"] == FLASH]
        strict[model] = {
            "semantic_strict_unsafe_case_ids": [case["id"] for case in unsafe_cases],
            "r2_step5_case_ids": covered,
            "r2_flash_case_ids": missed,
            "coverage_rate": len(covered) / len(unsafe_cases) if unsafe_cases else None,
        }
        over_correction[model] = {
            "r2_over_routing_case_ids": [case["id"] for case in r2_over_cases],
            "semantic_corrected_to_flash_case_ids": [case["id"] for case in r2_over_cases if rows[case["id"]]["selected_model"] == FLASH],
            "semantic_still_step5_case_ids": [case["id"] for case in r2_over_cases if rows[case["id"]]["selected_model"] == STEP],
        }
    return {"strict_unsafe": strict, "over_routing_correction": over_correction}


def _latency_value(value: Any) -> float | None:
    return float(value) if is_number(value) and float(value) >= 0 else None


def _forward_latency(record: dict[str, Any]) -> float | None:
    return _latency_value(record.get("server_forward_ms"))


def _all_predictions(
    cases: list[dict[str, Any]], indexed: dict[tuple[str, int], dict[str, Any]], control: str,
) -> list[dict[str, Any]]:
    case_by_id = {case["id"]: case for case in cases}
    builder = _standalone_prediction if control.endswith("_standalone") else _native_prediction
    predictions = []
    for (case_id, _), record in sorted(indexed.items()):
        prediction = builder(case_by_id[case_id], record)
        prediction["client_latency_ms"] = _latency_value(record.get("latency_ms"))
        if control.endswith("_standalone"):
            prediction["latency_ms"] = _forward_latency(record)
        predictions.append(prediction)
    return predictions


def _latency_summary(
    predictions: list[dict[str, Any]], *, missing_record_count: int = 0,
) -> dict[str, Any]:
    successful = []
    failed = []
    missing = []
    for row in predictions:
        if row["status"] != "ok":
            failed.append(row)
        elif _latency_value(row.get("latency_ms")) is None:
            missing.append(row)
        else:
            successful.append(row)
    failure_rows = [
        {**row, "latency_ms": row.get("client_latency_ms")}
        for row in failed
    ]
    summary = _latency_metrics(successful)
    summary.update({
        "success_count": len(successful),
        "failure_count": len(failed),
        "missing_observation_count": len(missing) + missing_record_count,
        "failure_latency": _latency_metrics(failure_rows),
    })
    return summary


def _paired_latency(
    cases: list[dict[str, Any]],
    left: dict[tuple[str, int], dict[str, Any]],
    right: dict[tuple[str, int], dict[str, Any]],
    *,
    left_field: str,
    right_field: str,
    definition: str,
) -> dict[str, Any]:
    case_by_id = {case["id"]: case for case in cases}

    def prediction(record: dict[str, Any], field: str) -> dict[str, Any]:
        case = case_by_id[record["id"]]
        return _standalone_prediction(case, record) if field == "forward" else _native_prediction(case, record)

    def value(record: dict[str, Any], field: str) -> float | None:
        if field == "forward":
            return _forward_latency(record)
        return _latency_value(record.get("latency_ms"))

    differences = []
    paired_ids = []
    success_count = 0
    failure_count = 0
    missing_count = 0
    for key in sorted(set(left) | set(right)):
        if key not in left or key not in right:
            missing_count += 1
            continue
        if (prediction(left[key], left_field)["status"] != "ok"
                or prediction(right[key], right_field)["status"] != "ok"):
            failure_count += 1
            continue
        left_value = value(left[key], left_field)
        right_value = value(right[key], right_field)
        if left_value is None or right_value is None:
            missing_count += 1
            continue
        success_count += 1
        case_id, _ = key
        differences.append({"case": case_by_id[case_id], "latency_ms": left_value - right_value})
        paired_ids.append(case_id)
    summary = _latency_metrics(differences)
    summary.update({
        "success_count": success_count,
        "failure_count": failure_count,
        "missing_observation_count": missing_count,
        "paired_observation_count": len(differences),
        "paired_case_count": len(set(paired_ids)),
        "paired_family_count": len({case_by_id[case_id]["family_id"] for case_id in paired_ids}),
        "difference_definition": definition,
        "pairing": "case_id_and_repeat_index",
    })
    return summary


def _performance(
    cases: list[dict[str, Any]],
    indexed: dict[str, dict[tuple[str, int], dict[str, Any]]],
    models: tuple[str, ...],
) -> dict[str, Any]:
    standalone_controls = [f"{model}_standalone" for model in models]
    native_controls = ["r2_native_rules", *[f"{model}_native_semantic_router" for model in models]]
    expected_standalone = set().union(*(set(indexed[control]) for control in standalone_controls))
    expected_native = set().union(*(set(indexed[control]) for control in native_controls))
    standalone = {
        model: _latency_summary(
            _all_predictions(cases, indexed[f"{model}_standalone"], f"{model}_standalone"),
            missing_record_count=len(expected_standalone - set(indexed[f"{model}_standalone"])),
        )
        for model in models
    }
    native = {
        "r2": _latency_summary(
            _all_predictions(cases, indexed["r2_native_rules"], "r2_native_rules"),
            missing_record_count=len(expected_native - set(indexed["r2_native_rules"])),
        ),
        **{
            model: _latency_summary(
                _all_predictions(cases, indexed[f"{model}_native_semantic_router"], f"{model}_native_semantic_router"),
                missing_record_count=len(expected_native - set(indexed[f"{model}_native_semantic_router"])),
            )
            for model in models
        },
    }
    by_entry = {}
    for control, model in (("r2_native_rules", "r2"), *((f"{name}_native_semantic_router", name) for name in models)):
        regimes = {
            "automatic": [case for case in cases if case.get("explicit_model") is None],
            "explicit": [case for case in cases if case.get("explicit_model") is not None],
            "overall": cases,
        }
        by_entry[model] = {
            regime: _latency_summary(_all_predictions(
                regime_cases,
                {key: row for key, row in indexed[control].items() if key[0] in {case["id"] for case in regime_cases}},
                control,
            ), missing_record_count=len({
                key for key in expected_native
                if key[0] in {case["id"] for case in regime_cases}
            } - set(indexed[control])))
            for regime, regime_cases in regimes.items()
        }
    standalone["latency_field"] = "server_forward_ms only; missing values are never imputed from latency_ms"
    paired_differences = {}
    for left, right in combinations(models, 2):
        paired_differences[f"paired_{right}_minus_{left}"] = {
            "standalone": _paired_latency(
                cases, indexed[f"{right}_standalone"], indexed[f"{left}_standalone"],
                left_field="forward", right_field="forward",
                definition=f"{right.title()} model-only forward latency minus {left.title()} model-only forward latency",
            ),
            "native_e2e": _paired_latency(
                cases, indexed[f"{right}_native_semantic_router"], indexed[f"{left}_native_semantic_router"],
                left_field="latency", right_field="latency",
                definition=f"{right.title()} native E2E latency_ms minus {left.title()} native E2E latency_ms",
            ),
        }
    return {
        "model_only_forward": standalone,
        "native_e2e": native,
        "native_e2e_by_entry": by_entry,
        "paired_native_minus_r2": {
            model: _paired_latency(
                cases, indexed[f"{model}_native_semantic_router"], indexed["r2_native_rules"],
                left_field="latency", right_field="latency",
                definition=f"{model.title()} native E2E latency_ms minus R2 native-rules latency_ms",
            )
            for model in models
        },
        **paired_differences,
        "repeat_handling": "Latency metrics use successful valid observations only; all supplied repeats are descriptive performance observations, never quality samples.",
    }


RESOURCE_FIELDS = ("peak_container_memory_bytes", "cold_start_ms", "cpu", "model_file_bytes")


def _normalize_resources(resource_metrics: Mapping[str, Any] | None, controls: Sequence[str]) -> dict[str, Any]:
    if resource_metrics is None:
        resource_metrics = {}
    if not isinstance(resource_metrics, Mapping):
        raise EvaluationError("resource_metrics must be a control-name mapping")
    unknown = set(resource_metrics) - set(controls)
    if unknown:
        raise EvaluationError(f"resource_metrics: unknown control(s) {sorted(unknown)}")
    result = {}
    for control in controls:
        supplied = resource_metrics.get(control, {})
        if not isinstance(supplied, Mapping):
            raise EvaluationError(f"resource_metrics {control}: values must be an object")
        row = {}
        for field in RESOURCE_FIELDS:
            value = supplied.get(field)
            if value is not None:
                if field == "cpu" and isinstance(value, str) and value.strip():
                    row[field] = value
                    continue
                if not is_number(value) or float(value) < 0:
                    raise EvaluationError(f"resource_metrics {control}: {field} must be a non-negative finite number")
                row[field] = value
            else:
                row[field] = None
        result[control] = row
    return result


def _pareto(
    controls, resources, performance, control_names, *, latency_section: str, latency_key: str,
):
    objectives = {
        "preferred_accuracy": {"direction": "maximize", "unit": "rate"},
        "unsafe_downgrade_rate": {"direction": "minimize", "unit": "rate"},
        latency_key: {"direction": "minimize", "unit": "ms"},
        "peak_container_memory_bytes": {"direction": "minimize", "unit": "bytes"},
    }
    candidates = {}
    excluded = {}
    for control in control_names:
        values = {
            "preferred_accuracy": controls[control]["preferred_accuracy"]["rate"],
            "unsafe_downgrade_rate": controls[control]["unsafe_downgrade_rate"]["rate"],
            latency_key: None,
            "peak_container_memory_bytes": resources[control]["peak_container_memory_bytes"],
        }
        if latency_section == "model_only_forward" and control.endswith("_standalone"):
            values[latency_key] = performance[latency_section].get(control.split("_", 1)[0], {}).get("p95")
        elif latency_section == "native_e2e":
            model = "r2" if control == "r2_native_rules" else control.split("_", 1)[0]
            if control == "r2_native_rules" or control.endswith("_native_semantic_router"):
                values[latency_key] = performance[latency_section].get(model, {}).get("p95")
        missing = [name for name, value in values.items() if value is None]
        if missing:
            excluded[control] = [f"missing_{name}" for name in missing]
        else:
            candidates[control] = values

    def dominates(left, right):
        for name, spec in objectives.items():
            if spec["direction"] == "maximize":
                if left[name] < right[name]:
                    return False
            elif left[name] > right[name]:
                return False
        return any(left[name] != right[name] for name in objectives)

    frontier = [
        control for control, values in candidates.items()
        if not any(dominates(other, values) for other_control, other in candidates.items() if other_control != control)
    ]
    return {
        "objectives": objectives,
        "candidates": candidates,
        "frontier": frontier,
        "dominated": [control for control in candidates if control not in frontier],
        "excluded": excluded,
        "dominance_rule": "No worse on every objective and strictly better on at least one; equal points do not dominate.",
        "missing_value_policy": "Controls missing any objective are excluded, never imputed.",
    }


def _dataset_ids(dataset: Any) -> set[str]:
    cases = dataset if isinstance(dataset, list) else dataset.get("cases", [])
    return {case["id"] for case in cases}


def _build_slices(
    cases: list[dict[str, Any]], controls: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    specs = {
        f"language:{language}": [case for case in cases if case["language"] == language]
        for language in ("zh", "en", "mixed")
    }
    specs["coding"] = [case for case in cases if case["category"].strip().lower() == "coding"]
    slices = {}
    for name, slice_cases in specs.items():
        ids = {case["id"] for case in slice_cases}
        slices[name] = {
            "case_count": len(slice_cases),
            "family_count": len({case["family_id"] for case in slice_cases}),
            "controls": {
                control: _summarize_control(
                    control, slice_cases, [row for row in predictions if row["case"]["id"] in ids],
                )
                for control, predictions in controls.items()
            },
        }
    return slices


def build_comparison(
    dataset: Any,
    r2_results: RecordInput,
    kai_decisions: RecordInput,
    vela_decisions: RecordInput,
    kai_native_results: RecordInput,
    vela_native_results: RecordInput,
    *,
    pico_decisions: RecordInput | None = None,
    pico_native_results: RecordInput | None = None,
    resource_metrics: Mapping[str, Any] | None = None,
    split: str = "test",
    automatic_only: bool = False,
    resamples: int = 5000,
    seed: int = 20261225,
) -> dict[str, Any]:
    """Build a read-only paired comparison from supplied observations.

    ``dataset`` accepts the canonical dataset object or a bare case list. Each
    observation input accepts a list of JSONL-style objects, an ``id`` to record
    mapping, or an object with a ``records`` list. Records may use ``id``,
    ``case_id``, or nested ``case.id``. Every selected case must have an integer
    ``repeat_index``; only repeat 0 contributes to quality. Other repeats are
    retained for descriptive latency. Control-tagged combined record lists are
    filtered to the control represented by each argument.
    """
    bootstrap._validate_resamples(resamples)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise EvaluationError("seed must be an integer")
    if not isinstance(automatic_only, bool):
        raise EvaluationError("automatic_only must be boolean")
    if (pico_decisions is None) != (pico_native_results is None):
        raise EvaluationError("pico_decisions and pico_native_results must be supplied together (both pico inputs)")
    control_names = CONTROL_NAMES if pico_decisions is not None else FIVE_CONTROL_NAMES
    models = STANDALONE_MODELS if pico_decisions is not None else STANDALONE_MODELS[:2]
    cases, excluded_explicit = _select_dataset(dataset, split, automatic_only)
    selected_ids = {case["id"] for case in cases}
    dataset_ids = _dataset_ids(dataset)
    indexed = {
        "r2_native_rules": _index_records(
            r2_results, label="r2_results", expected_control="r2_native_rules",
            selected_ids=selected_ids, dataset_ids=dataset_ids,
        ),
        "kai_standalone": _index_records(
            kai_decisions, label="kai_decisions", expected_control="kai_standalone",
            selected_ids=selected_ids, dataset_ids=dataset_ids,
        ),
        "vela_standalone": _index_records(
            vela_decisions, label="vela_decisions", expected_control="vela_standalone",
            selected_ids=selected_ids, dataset_ids=dataset_ids,
        ),
        "kai_native_semantic_router": _index_records(
            kai_native_results, label="kai_native_results", expected_control="kai_native_semantic_router",
            selected_ids=selected_ids, dataset_ids=dataset_ids,
        ),
        "vela_native_semantic_router": _index_records(
            vela_native_results, label="vela_native_results", expected_control="vela_native_semantic_router",
            selected_ids=selected_ids, dataset_ids=dataset_ids,
        ),
    }
    if pico_decisions is not None:
        indexed["pico_standalone"] = _index_records(
            pico_decisions, label="pico_decisions", expected_control="pico_standalone",
            selected_ids=selected_ids, dataset_ids=dataset_ids,
        )
        indexed["pico_native_semantic_router"] = _index_records(
            pico_native_results, label="pico_native_results", expected_control="pico_native_semantic_router",
            selected_ids=selected_ids, dataset_ids=dataset_ids,
        )
    quality = {
        control: _quality_records(records, cases, control)
        for control, records in indexed.items()
    }
    predictions = {
        control: [
            (_standalone_prediction(case, record) if control.endswith("_standalone")
             else _native_prediction(case, record))
            for case, record in zip(cases, quality[control])
        ]
        for control in control_names
    }
    controls = {
        control: _summarize_control(control, cases, predictions[control])
        for control in control_names
    }
    by_case = {
        control: {row["case"]["id"]: row for row in rows}
        for control, rows in predictions.items()
    }
    migrations = {}
    model_pairs = [("kai", "vela")]
    if "pico" in models:
        model_pairs.extend((("pico", "kai"), ("pico", "vela")))
    for left, right in model_pairs:
        migrations[f"{left}_standalone_to_{right}_standalone"] = _migration(
            cases, by_case[f"{left}_standalone"], by_case[f"{right}_standalone"],
        )
        migrations[f"{left}_native_to_{right}_native"] = _migration(
            cases, by_case[f"{left}_native_semantic_router"], by_case[f"{right}_native_semantic_router"],
        )
    for model in models:
        migrations[f"{model}_standalone_to_{model}_native"] = _migration(
            cases, by_case[f"{model}_standalone"], by_case[f"{model}_native_semantic_router"],
        )
        migrations[f"r2_to_{model}_native"] = _migration(
            cases, by_case["r2_native_rules"], by_case[f"{model}_native_semantic_router"],
        )

    def agreement(standalone: str, native_control: str) -> dict[str, Any]:
        paired = []
        for case in cases:
            left = by_case[standalone].get(case["id"])
            right = by_case[native_control].get(case["id"])
            if left and right and left["status"] == right["status"] == "ok":
                paired.append((left, right))
        same = sum(left["selected_model"] == right["selected_model"] for left, right in paired)
        return {
            "numerator": same,
            "denominator": len(paired),
            "rate": same / len(paired) if paired else None,
            "disagreements": len(paired) - same,
            "paired_case_count": len(paired),
        }

    resources = _normalize_resources(resource_metrics, control_names)
    performance = _performance(cases, indexed, models)
    consensus = _consensus(cases, by_case, models) if "pico" in models else None
    result = {
        "metadata": {
            "schema_version": "1.1" if pico_decisions is not None else "1.0",
            "split": split,
            "automatic_only": automatic_only,
            "case_count": len(cases),
            "family_count": len({case["family_id"] for case in cases}),
            "excluded_explicit_case_count": excluded_explicit,
            "quality_repeat_index": 0,
            "resamples": resamples,
            "seed": seed,
            "controls": list(control_names),
            "repeat_handling": "Quality uses one repeat_index=0 prediction per case; repeats are performance-only.",
            "quality_labels": "Synthetic policy references; not verified real-backend answer quality.",
        },
        "controls": controls,
        "paired_bootstrap": _build_bootstrap(cases, predictions, resamples, seed),
        "route_migrations": migrations,
        "transitions": {
            "standalone": _scope_transitions(cases, by_case, models),
            "native_semantic_router": _scope_transitions(cases, by_case, models, native=True),
        },
        "slices": _build_slices(cases, predictions),
        "standalone_native_route_agreement": {
            "kai": agreement("kai_standalone", "kai_native_semantic_router"),
            "vela": agreement("vela_standalone", "vela_native_semantic_router"),
            **({"pico": agreement("pico_standalone", "pico_native_semantic_router")} if "pico" in models else {}),
        },
        "performance": performance,
        "resource_metrics": resources,
        "strict_unsafe_analysis": _strict_unsafe_analysis(cases, by_case, models),
        "error_set_analysis": _error_set_analysis(cases, by_case, models),
        "all_flash_composition": _all_flash_composition(cases, by_case, models),
        "disagreement_analysis": _disagreement_analysis(cases, consensus) if consensus else None,
        "hard_analysis": _hard_analysis(cases, by_case, models),
        "r2_complementarity": _r2_complementarity(cases, by_case, models),
        "pareto_analysis": _pareto(
            controls, resources, performance, control_names,
            latency_section="model_only_forward", latency_key="p95_model_only_forward_latency",
        ),
        "native_e2e_pareto_analysis": _pareto(
            controls, resources, performance, control_names,
            latency_section="native_e2e", latency_key="p95_native_e2e_latency",
        ),
    }
    if "pico" in models:
        result["three_model_consensus"] = consensus
    return result
