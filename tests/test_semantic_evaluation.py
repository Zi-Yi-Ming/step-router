from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from step_router.semantic_evaluation import (
    EvaluationError,
    evaluate,
    load_dataset,
    route_case,
    run_evaluation,
    select_cases,
)


FLASH = "step-3.7-flash"
STEP = "step-5"
MODEL_ID = "synthetic-decision-model"
MODEL_REVISION = "unit-test"
MODEL_SHA256 = "a" * 64
QUESTION_PROFILE = "unit-test-profile"
INPUT_VIEW = "current-user"
NO_MANIFEST_MODELS = {
    "vela": {
        "id": "vllm-sr/Vela-2.0-0.3B",
        "revision": "a3209a50dc3ebd7e3b7520440d8fba666000f4c4",
        "model_sha256": "7e786f91413961d76a8b85318f70fea1509124fe33709a8c12d6badf8d2ccda4",
    },
    "pico": {
        "id": "vllm-sr/vela3.1-pico-150m",
        "revision": "dad77ad7a83c884b3e608a58c13cf25beba00803",
        "model_sha256": "d3421c0e7d3510bb438179369402a6e1c6ada6bdab7aa217e630e4dee380c268",
    },
}
CANONICAL_QUESTION = {
    "type": "choice",
    "instructions": "How difficult is this request to answer well?",
    "criteria": {
        "easy": "straightforward retrieval, rewriting or formatting",
        "medium": "several steps of reasoning or a moderate amount of code or analysis",
        "hard": "advanced multi-step reasoning or specialized expertise",
    },
}
QUESTION_TEMPLATE = {
    "type": "choice",
    "instructions": "Synthetic difficulty question",
    "criteria": {"easy": "simple", "medium": "moderate", "hard": "complex"},
}


def canonical_hash(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


PROMPT_SHA256 = canonical_hash({"question": QUESTION_TEMPLATE})


def prompt_hash(case_row):
    state = next(
        message["content"] for message in reversed(case_row["messages"])
        if message.get("role") == "user" and isinstance(message.get("content"), str) and message["content"]
    )
    return canonical_hash({
        "state": state,
        "questions": {"complexity": QUESTION_TEMPLATE},
        "options": {"return_meta": True},
    })


def case(case_id, **overrides):
    row = {
        "id": case_id,
        "family_id": f"family-{case_id}",
        "language": "en",
        "category": "coding",
        "messages": [{"role": "user", "content": f"Synthetic case {case_id}"}],
        "tools": [],
        "difficulty": "easy",
        "preferred_model": FLASH,
        "acceptable_models": [FLASH],
        "requires_history": False,
        "active_tool_loop": False,
        "label_confidence": 1.0,
        "rationale": "Synthetic unit-test case.",
        "source": "unit-test",
        "split": "development",
        "tags": [],
        "explicit_model": None,
    }
    row.update(overrides)
    return row


def dataset(cases):
    return {
        "schema_version": "1.0",
        "dataset_version": "unit-test-v1",
        "source": "synthetic-unit-test",
        "seed": 17,
        "cases": cases,
    }


def decision(case_id, difficulty="easy", confidence=0.9, **overrides):
    row = {
        "id": case_id,
        "status": "ok",
        "difficulty": difficulty,
        "confidence": confidence,
        "probabilities": {"easy": confidence, "medium": 0.05, "hard": 0.05},
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "model_sha256": MODEL_SHA256,
        "question_profile": QUESTION_PROFILE,
        "input_view": INPUT_VIEW,
        "prompt_hash": prompt_hash(case(case_id)),
        "repeat_index": 0,
        "latency_ms": 12.5,
        "error": None,
    }
    row.update(overrides)
    return row


def native(case_id, selected_model=FLASH, selected_decision="flash-simple", **overrides):
    row = {
        "id": case_id,
        "status": "ok",
        "selected_model": selected_model,
        "selected_decision": selected_decision,
        "latency_ms": 4.5,
        "source": "native-router-unit-test",
        "error": None,
    }
    row.update(overrides)
    return row


def native_for_case(
    case_row, *, entrypoint="step-router",
    execution_kind="native_rule_with_mock_upstream", **overrides,
):
    aliases = {"step-5": "step-5-explicit", "step-3.7-flash": "step-3.7-flash-explicit"}
    requested_model = aliases.get(case_row["explicit_model"], entrypoint)
    body = {
        "model": requested_model,
        "messages": case_row["messages"],
        "max_tokens": 64,
        "temperature": 0,
        "stream": False,
    }
    if case_row["tools"]:
        body["tools"] = case_row["tools"]
    row = native(
        case_row["id"],
        source="native-router-v0.5.0",
        repeat_index=0,
        requested_model=requested_model,
        request_hash=canonical_hash(body),
        execution_kind=execution_kind,
    )
    row.update(overrides)
    return row


class RoutingTests(unittest.TestCase):
    def test_fixed_strategies_do_not_need_external_observations(self):
        self.assertEqual(route_case(case("a"), "R0")["selected_model"], STEP)
        self.assertEqual(route_case(case("a"), "R1")["selected_model"], FLASH)

    def test_r2_never_approximates_missing_native_results(self):
        row = route_case(case("a"), "R2")
        self.assertEqual(row["status"], "unavailable")
        self.assertIsNone(row["selected_model"])
        self.assertEqual(row["provenance"], "native_router_jsonl_not_supplied")

    def test_r2_uses_only_supplied_native_selection(self):
        row = route_case(
            case("a", preferred_model=STEP),
            "R2",
            native=native("a", selected_model=STEP, selected_decision="step-hard"),
        )
        self.assertEqual(row["selected_model"], STEP)
        self.assertEqual(row["provenance"], "native_router_jsonl")
        self.assertEqual(row["latency_ms"], 4.5)

    def test_r3_maps_difficulty_and_propagates_unavailable_status(self):
        row = route_case(case("a"), "R3", decision=decision("a", difficulty="hard"))
        self.assertEqual(row["selected_model"], STEP)
        self.assertEqual(row["semantic_difficulty"], "hard")
        missing = route_case(case("a"), "R3")
        self.assertEqual(missing["status"], "unavailable")
        self.assertIsNone(missing["selected_model"])

    def test_protection_uses_explicit_model_before_default_step(self):
        explicit = route_case(
            case("a", explicit_model=FLASH),
            "R4",
            decision=decision("a", difficulty="hard"),
            hybrid_mode="protect_only",
        )
        self.assertEqual(explicit["selected_model"], FLASH)
        self.assertEqual(explicit["provenance"], "protection_rule")
        history = route_case(
            case("a", requires_history=True),
            "R4",
            decision=decision("a", difficulty="easy"),
            hybrid_mode="protect_only",
        )
        self.assertEqual(history["selected_model"], STEP)

    def test_protect_only_routes_unprotected_cases_semantically(self):
        row = route_case(
            case("a"),
            "R4",
            decision=decision("a", difficulty="medium"),
            hybrid_mode="protect_only",
        )
        self.assertEqual(row["selected_model"], STEP)

    def test_rule_simple_review_threshold_is_inclusive(self):
        kwargs = {
            "strategy": "R4",
            "native": native("a"),
            "decision": decision("a", difficulty="easy", confidence=0.8),
            "hybrid_mode": "rule_simple_review",
            "confidence_threshold": 0.8,
        }
        self.assertEqual(route_case(case("a"), **kwargs)["selected_model"], FLASH)
        kwargs["decision"] = decision("a", difficulty="easy", confidence=0.79)
        self.assertEqual(route_case(case("a"), **kwargs)["selected_model"], STEP)
        kwargs["decision"] = decision("a", difficulty="medium", confidence=0.99)
        self.assertEqual(route_case(case("a"), **kwargs)["selected_model"], STEP)

    def test_rule_simple_review_requires_native_observation_for_unprotected_case(self):
        row = route_case(
            case("a"),
            "R4",
            decision=decision("a"),
            hybrid_mode="rule_simple_review",
        )
        self.assertEqual(row["status"], "unavailable")
        self.assertIsNone(row["selected_model"])

    def test_r4_is_unavailable_without_decision_even_when_protected(self):
        row = route_case(case("a", requires_history=True), "R4", hybrid_mode="protect_only")
        self.assertEqual(row["status"], "unavailable")
        self.assertIsNone(row["selected_model"])

    def test_protect_else_semantic_matches_protect_only_routing(self):
        for difficulty, expected in (("easy", FLASH), ("hard", STEP)):
            with self.subTest(difficulty=difficulty):
                row = route_case(
                    case("a"),
                    "R4",
                    decision=decision("a", difficulty=difficulty),
                    hybrid_mode="protect_else_semantic",
                )
                self.assertEqual(row["selected_model"], expected)


class MetricTests(unittest.TestCase):
    def test_routing_metrics_report_hand_checked_numerators_and_denominators(self):
        cases = [
            case("a", preferred_model=STEP, acceptable_models=[STEP]),
            case("b", preferred_model=STEP, acceptable_models=[STEP, FLASH]),
            case("c", difficulty="hard", preferred_model=FLASH, acceptable_models=[FLASH]),
            case("d", preferred_model=FLASH, acceptable_models=[FLASH]),
            case("e", difficulty="hard", preferred_model=FLASH, acceptable_models=[FLASH]),
        ]
        result = evaluate(
            dataset(cases),
            decisions=[
                decision("a", "easy"),
                decision("b", "easy"),
                decision("c", "easy"),
                decision("d", "hard"),
                decision("e", "hard"),
            ],
            strategies=["R3"],
        )
        metrics = result["metrics"]["strategies"]["R3"]
        routing = metrics["model_routing"]
        self.assertEqual(routing["preferred_agreement"], {"numerator": 1, "denominator": 5, "rate": 1 / 5})
        self.assertEqual(routing["acceptable"]["numerator"], 2)
        self.assertEqual(routing["flash"]["numerator"], 3)
        self.assertEqual(routing["step5"]["numerator"], 2)
        self.assertEqual(metrics["unsafe_downgrade"]["numerator"], 2)
        self.assertEqual(metrics["unsafe_downgrade"]["denominator"], 2)
        self.assertEqual(metrics["flash_unacceptable_downgrade"]["numerator"], 1)
        self.assertEqual(metrics["flash_unacceptable_downgrade"]["denominator"], 1)
        self.assertEqual(metrics["over_routing"]["flash_only_easy"]["numerator"], 1)
        self.assertEqual(metrics["over_routing"]["flash_only_easy"]["denominator"], 1)
        self.assertEqual(metrics["over_routing"]["flash_only_acceptable"]["numerator"], 2)
        self.assertEqual(metrics["over_routing"]["flash_only_acceptable"]["denominator"], 3)
        self.assertEqual(metrics["over_routing"]["two_model_acceptable"]["denominator"], 1)
        self.assertEqual(
            routing["step5_preferred_to_flash_rate"],
            {"numerator": 2, "denominator": 2, "rate": 1.0,
             "eligible_cases": 2, "unrouted_cases": 0},
        )
        self.assertEqual(
            routing["unsafe_downgrade_rate"],
            {"numerator": 1, "denominator": 1, "rate": 1.0,
             "eligible_cases": 1, "unrouted_cases": 0},
        )
        self.assertEqual(
            routing["over_routing_rate"],
            {"numerator": 2, "denominator": 3, "rate": 2 / 3,
             "eligible_cases": 3, "unrouted_cases": 0},
        )
        self.assertEqual(
            routing["easy_over_routing_rate"],
            {"numerator": 1, "denominator": 1, "rate": 1.0,
             "eligible_cases": 1, "unrouted_cases": 0},
        )
        self.assertEqual(routing["both_acceptable_selection"]["flash"]["numerator"], 1)
        self.assertEqual(routing["both_acceptable_selection"]["flash"]["denominator"], 1)
        self.assertEqual(routing["both_acceptable_selection"]["step5"]["numerator"], 0)
        self.assertEqual(routing["both_acceptable_selection"]["step5"]["denominator"], 1)

    def test_both_acceptable_selection_is_order_independent_and_not_a_safety_error(self):
        cases = [
            case("a", preferred_model=STEP, acceptable_models=[STEP]),
            case("b", preferred_model=STEP, acceptable_models=[STEP, FLASH]),
            case("c", preferred_model=FLASH, acceptable_models=[FLASH, STEP]),
            case("d", preferred_model=STEP, acceptable_models=[STEP, FLASH]),
        ]
        result = evaluate(
            dataset(cases),
            decisions=[decision("a", "easy"), decision("b", "easy"),
                       decision("c", "hard"), decision("d", "hard")],
            strategies=["R3"],
        )
        routing = result["metrics"]["strategies"]["R3"]["model_routing"]
        both = routing["both_acceptable_selection"]
        self.assertEqual(both["flash"], {"numerator": 1, "denominator": 3, "rate": 1 / 3})
        self.assertEqual(both["step5"], {"numerator": 2, "denominator": 3, "rate": 2 / 3})
        self.assertEqual(both["eligible_cases"], 3)
        self.assertEqual(both["unrouted_cases"], 0)
        self.assertEqual(routing["unsafe_downgrade_rate"]["numerator"], 1)
        self.assertEqual(routing["unsafe_downgrade_rate"]["denominator"], 1)
        self.assertEqual(routing["unsafe_downgrade"]["numerator"], 2)
        self.assertEqual(routing["unsafe_downgrade"]["denominator"], 3)

    def test_missing_and_failed_predictions_produce_null_not_zero_rates(self):
        cases = [
            case("a", preferred_model=STEP, acceptable_models=[STEP]),
            case("b", preferred_model=FLASH, acceptable_models=[FLASH]),
            case("c", preferred_model=FLASH, acceptable_models=[STEP, FLASH]),
        ]
        result = evaluate(
            dataset(cases),
            decisions=[
                decision("a", status="timeout", difficulty=None, confidence=None, latency_ms=None),
                decision("c", status="error", difficulty=None, confidence=None, error="synthetic", latency_ms=None),
            ],
            strategies=["R3"],
        )
        metrics = result["metrics"]["strategies"]["R3"]
        self.assertEqual(metrics["status_counts"]["timeout"], 1)
        self.assertEqual(metrics["status_counts"]["error"], 1)
        self.assertEqual(metrics["status_counts"]["unavailable"], 1)
        self.assertIsNone(metrics["model_routing"]["preferred_agreement"]["rate"])
        for metric in (
            "step5_preferred_to_flash_rate", "unsafe_downgrade_rate",
            "over_routing_rate", "easy_over_routing_rate",
        ):
            with self.subTest(metric=metric):
                canonical = metrics["model_routing"][metric]
                self.assertEqual(canonical["numerator"], 0)
                self.assertEqual(canonical["denominator"], 0)
                self.assertIsNone(canonical["rate"])
                self.assertEqual(canonical["eligible_cases"], 1)
                self.assertEqual(canonical["unrouted_cases"], 1)
        both = metrics["model_routing"]["both_acceptable_selection"]
        for model in ("flash", "step5"):
            with self.subTest(model=model):
                self.assertEqual(both[model]["numerator"], 0)
                self.assertEqual(both[model]["denominator"], 0)
                self.assertIsNone(both[model]["rate"])
        self.assertEqual(both["eligible_cases"], 1)
        self.assertEqual(both["unrouted_cases"], 1)
        self.assertIsNone(metrics["difficulty"]["accuracy"])
        self.assertIsNone(metrics["latency"]["mean"])
        self.assertEqual(metrics["latency"]["sample_count"], 0)

    def test_confusion_matrix_and_macro_f1_are_hand_computed(self):
        cases = [case("a", difficulty="easy"), case("b", difficulty="medium"), case("c", difficulty="hard")]
        result = evaluate(
            dataset(cases),
            decisions=[decision("a", "easy"), decision("b", "hard"), decision("c", "hard")],
            strategies=["R3"],
        )
        difficulty = result["metrics"]["strategies"]["R3"]["difficulty"]
        self.assertEqual(difficulty["accuracy"], 2 / 3)
        self.assertEqual(
            difficulty["confusion_matrix"],
            {
                "easy": {"easy": 1, "medium": 0, "hard": 0},
                "medium": {"easy": 0, "medium": 0, "hard": 1},
                "hard": {"easy": 0, "medium": 0, "hard": 1},
            },
        )
        self.assertEqual(difficulty["per_class"]["easy"]["f1"], 1.0)
        self.assertEqual(difficulty["per_class"]["medium"]["f1"], 0.0)
        self.assertAlmostEqual(difficulty["macro_f1"], (1 + 0 + 2 / 3) / 3)
        self.assertEqual(difficulty["role"], "classifier")

    def test_r4_difficulty_is_explicitly_diagnostic(self):
        result = evaluate(
            dataset([case("a", difficulty="easy")]),
            decisions=[decision("a", "easy")],
            strategies=["R4"],
        )
        difficulty = result["metrics"]["strategies"]["R4"]["difficulty"]
        self.assertEqual(difficulty["role"], "diagnostic")
        self.assertEqual(difficulty["accuracy"], 1.0)

    def test_latency_summary_is_descriptive_and_uses_supplied_values(self):
        cases = [case("a"), case("b"), case("c")]
        result = evaluate(
            dataset(cases),
            decisions=[decision("a", latency_ms=10), decision("b", latency_ms=20), decision("c", latency_ms=30)],
            strategies=["R3"],
        )
        latency = result["metrics"]["strategies"]["R3"]["latency"]
        self.assertEqual(latency["sample_count"], 3)
        self.assertEqual(latency["task_sample_count"], 3)
        self.assertEqual(latency["mean"], 20)
        self.assertEqual(latency["p50"], 20)
        self.assertTrue(latency["repeats_not_independent"])

    def test_scenario_slices_include_language_category_tags_and_history(self):
        cases = [
            case("a", language="zh", category="coding", tags=["keyword_conflict"]),
            case("b", language="mixed", category="tool_calling", active_tool_loop=True),
            case("c", language="en", category="debugging", requires_history=True),
            case("d", language="en", category="text", tags=["history_dependent"]),
        ]
        result = evaluate(
            dataset(cases),
            decisions=[decision("a"), decision("b"), decision("c"), decision("d")],
            strategies=["R3"],
        )
        slices = result["metrics"]["strategies"]["R3"]["scenario_slices"]
        self.assertEqual(slices["language:zh"]["case_count"], 1)
        self.assertEqual(slices["language:mixed"]["case_count"], 1)
        self.assertEqual(slices["scenario:coding"]["case_count"], 1)
        self.assertEqual(slices["scenario:keyword_conflict"]["case_count"], 1)
        self.assertEqual(slices["scenario:tool_calling"]["case_count"], 1)
        self.assertEqual(slices["scenario:history-dependent"]["case_count"], 2)

    def test_paired_comparisons_use_intersection_and_label_approximate_ci(self):
        cases = [case("a"), case("b"), case("c")]
        result = evaluate(
            dataset(cases),
            decisions=[decision("a"), decision("b")],
            strategies=["R0", "R3"],
            include_comparisons=True,
        )
        comparison = result["comparisons"][0]
        self.assertEqual(comparison["left_strategy"], "R0")
        self.assertEqual(comparison["right_strategy"], "R3")
        preferred = next(row for row in comparison["metrics"] if row["metric"] == "preferred_agreement")
        self.assertEqual(preferred["paired_n"], 2)
        self.assertEqual(preferred["difference"], -1.0)
        self.assertIn("approximate", preferred["ci_method"])
        self.assertIsNotNone(preferred["ci95_low"])

    def test_paired_comparisons_include_canonical_and_legacy_metrics(self):
        cases = [
            case("a", preferred_model=STEP, acceptable_models=[STEP]),
            case("b", preferred_model=STEP, acceptable_models=[STEP, FLASH]),
            case("c", preferred_model=FLASH, acceptable_models=[FLASH]),
            case("d", difficulty="hard", preferred_model=FLASH, acceptable_models=[FLASH]),
            case("e", preferred_model=FLASH, acceptable_models=[FLASH, STEP]),
        ]
        result = evaluate(dataset(cases), strategies=["R0", "R1"])
        metrics = {row["metric"]: row for row in result["comparisons"][0]["metrics"]}
        expected = {
            "step5_preferred_to_flash_rate": (2, 0, 2, -1.0),
            "unsafe_downgrade_rate": (1, 0, 1, -1.0),
            "over_routing_rate": (2, 2, 0, 1.0),
            "easy_over_routing_rate": (1, 1, 0, 1.0),
            "both_acceptable_flash_rate": (2, 0, 2, -1.0),
            "both_acceptable_step5_rate": (2, 2, 0, 1.0),
        }
        for metric, (denominator, left, right, difference) in expected.items():
            with self.subTest(metric=metric):
                paired = metrics[metric]
                self.assertEqual(paired["paired_n"], denominator)
                self.assertEqual(paired["left_denominator"], denominator)
                self.assertEqual(paired["right_denominator"], denominator)
                self.assertEqual(paired["left_numerator"], left)
                self.assertEqual(paired["right_numerator"], right)
                self.assertEqual(paired["difference"], difference)
        self.assertEqual(metrics["unsafe_downgrade"]["paired_n"], 2)
        self.assertEqual(metrics["unsafe_downgrade"]["right_numerator"], 2)
        self.assertEqual(metrics["flash_unacceptable_downgrade"]["paired_n"], 1)
        self.assertEqual(metrics["over_routing_flash_only_acceptable"]["paired_n"], 2)
        self.assertEqual(metrics["over_routing_flash_only_easy"]["paired_n"], 1)


class ValidationAndStatusTests(unittest.TestCase):
    def test_dataset_rejects_duplicate_ids_and_family_split_leakage(self):
        with self.assertRaises(EvaluationError):
            load_dataset_from_object(dataset([case("a"), case("a")]))
        leaked = dataset([
            case("a", family_id="shared"),
            case("b", family_id="shared", split="test"),
        ])
        with self.assertRaises(EvaluationError):
            load_dataset_from_object(leaked)

    def test_dataset_rejects_invalid_acceptable_models(self):
        with self.assertRaises(EvaluationError):
            load_dataset_from_object(dataset([case("a", acceptable_models=["unknown-model"])]))

    def test_dataset_accepts_numeric_schema_and_categorical_label_confidence(self):
        value = dataset([case("a", label_confidence="high")])
        value["schema_version"] = 1
        loaded = load_dataset_from_object(value)
        self.assertEqual(loaded["schema_version"], 1)
        self.assertEqual(loaded["cases"][0]["label_confidence"], "high")

    def test_split_selection_does_not_mutate_dataset(self):
        source = dataset([case("a"), case("b", split="test")])
        load_dataset_from_object(source)
        self.assertEqual([row["id"] for row in select_cases(source, "development")], ["a"])
        self.assertEqual([row["id"] for row in select_cases(source, "test")], ["b"])
        self.assertEqual(len(select_cases(source, "all")), 2)

    def test_native_timeout_and_error_statuses_are_not_converted_to_ok(self):
        for status in ("timeout", "error", "unavailable"):
            with self.subTest(status=status):
                row = route_case(case("a"), "R2", native=native("a", status=status, selected_model=None, selected_decision=None))
                self.assertEqual(row["status"], status)
                self.assertIsNone(row["selected_model"])

    def test_decision_failure_statuses_propagate_to_r3(self):
        for status in ("timeout", "error", "unavailable"):
            with self.subTest(status=status):
                row = route_case(
                    case("a"),
                    "R3",
                    decision=decision("a", status=status, difficulty=None, confidence=None),
                )
                self.assertEqual(row["status"], status)
                self.assertIsNone(row["selected_model"])

    def test_unknown_native_model_is_an_error_not_an_approximation(self):
        row = route_case(case("a"), "R2", native=native("a", selected_model="invented-model"))
        self.assertEqual(row["status"], "error")
        self.assertIsNone(row["selected_model"])

    def test_invalid_strategy_and_threshold_are_rejected(self):
        with self.assertRaises(EvaluationError):
            route_case(case("a"), "R5")
        with self.assertRaises(EvaluationError):
            route_case(
                case("a"),
                "R4",
                decision=decision("a"),
                hybrid_mode="rule_simple_review",
                confidence_threshold=1.1,
            )


def load_dataset_from_object(value):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cases.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        return load_dataset(path)


def write_inputs(tmp, cases):
    dataset_path = Path(tmp) / "cases.json"
    decisions_path = Path(tmp) / "decisions.jsonl"
    r2_path = Path(tmp) / "r2.jsonl"
    dataset_path.write_text(json.dumps(dataset(cases)), encoding="utf-8")
    decisions = [decision(row["id"], row["difficulty"], prompt_hash=prompt_hash(row)) for row in cases]
    decisions_path.write_text("".join(json.dumps(row) + "\n" for row in decisions), encoding="utf-8")
    r2_rows = [native_for_case(row, selected_model=FLASH if row["difficulty"] == "easy" else STEP,
                               selected_decision="flash-simple" if row["difficulty"] == "easy" else "step-hard")
               for row in cases]
    r2_path.write_text("".join(json.dumps(row) + "\n" for row in r2_rows), encoding="utf-8")
    return dataset_path, decisions_path, r2_path


def frozen_policy(dataset_path):
    source = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    return {
        "schema_version": 1,
        "policy_revision": "test-v1",
        "selection_split": "development",
        "test_set_touched_before_freeze": False,
        "dataset": {
            "version": source["dataset_version"],
            "sha256": hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest(),
        },
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION, "model_sha256": MODEL_SHA256},
        "decision": {
            "question_profile": QUESTION_PROFILE,
            "input_view": INPUT_VIEW,
            "instructions": QUESTION_TEMPLATE["instructions"],
            "criteria": QUESTION_TEMPLATE["criteria"],
            "prompt_sha256": PROMPT_SHA256,
        },
        "strategies": {
            "R0": {"kind": "fixed", "model": STEP},
            "R1": {"kind": "fixed", "model": FLASH},
            "R2": {"kind": "native_rule_observation", "approximation": False},
            "R3": {
                "kind": "semantic_mapping",
                "mapping": {"easy": FLASH, "medium": STEP, "hard": STEP},
                "fallback": STEP,
            },
            "R4": {
                "kind": "offline_hybrid_composition",
                "mode": "protect_only",
                "confidence_threshold": 0.5,
                "threshold_used": False,
                "protected_fields": ["explicit_model", "requires_history", "active_tool_loop"],
            },
        },
    }


def write_policy(tmp, dataset_path, policy=None):
    path = Path(tmp) / "policy.json"
    value = frozen_policy(dataset_path) if policy is None else policy
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def write_no_manifest_inputs(tmp, profile):
    root = Path(__file__).resolve().parents[1]
    case_row = case("a")
    dataset_path = Path(tmp) / "cases.json"
    dataset_path.write_text(json.dumps(dataset([case_row])), encoding="utf-8")
    policy = json.loads(
        (root / f"config/semantic-routing-{profile}-policy.json").read_text(encoding="utf-8")
    )
    policy["dataset"].update({
        "version": "unit-test-v1",
        "sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
    })
    policy_path = Path(tmp) / f"{profile}-policy.json"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    question = CANONICAL_QUESTION
    identity = NO_MANIFEST_MODELS[profile]
    record = decision(
        case_row["id"],
        model_id=identity["id"],
        revision=identity["revision"],
        model_sha256=identity["model_sha256"],
        question_profile="upstream-canonical",
        input_view="current-user",
        class_order=["easy", "medium", "hard"],
        confidence_definition="choice_margin_normalized",
        prompt_hash=canonical_hash({
            "state": case_row["messages"][0]["content"],
            "questions": {"complexity": question},
            "options": {"return_meta": True},
        }),
        manifest_sha256=None,
        expected_model_identity=dict(identity),
        observed_model_identity=dict(identity),
        runtime_meta=dict(identity),
    )
    decisions_path = Path(tmp) / f"{profile}-decisions.jsonl"
    decisions_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return dataset_path, policy_path, decisions_path


class FrozenPolicyTests(unittest.TestCase):
    def test_frozen_policy_accepts_vela_and_pico_without_manifest_hashes(self):
        revisions = {"vela": "phase-4c-2-vela-v1", "pico": "phase-4c-2-pico-v1"}
        for profile, revision in revisions.items():
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as tmp:
                dataset_path, policy_path, decisions_path = write_no_manifest_inputs(tmp, profile)
                run = run_evaluation(
                    dataset_path, Path(tmp) / "out", strategies=["R3"],
                    decisions_path=decisions_path, policy_path=policy_path, dry_run=True,
                )
                self.assertEqual(run["evaluation_mode"], "frozen_policy")
                self.assertEqual(run["policy"]["validation"], "verified")
                self.assertEqual(run["policy"]["policy_revision"], revision)
                self.assertEqual(run["status_counts"]["R3"]["ok"], 1)
                self.assertEqual(
                    run["strategy_config"]["R3"]["mapping"],
                    {"easy": FLASH, "medium": STEP, "hard": STEP},
                )

    def test_frozen_vela_and_pico_policies_reject_wrong_decision_identity(self):
        for profile in NO_MANIFEST_MODELS:
            other_profile = "pico" if profile == "vela" else "vela"
            other_identity = NO_MANIFEST_MODELS[other_profile]
            mismatches = {
                "model_id": other_identity["id"],
                "revision": other_identity["revision"],
                "model_sha256": other_identity["model_sha256"],
                "prompt_hash": "0" * 64,
            }
            for field, value in mismatches.items():
                with self.subTest(profile=profile, field=field), tempfile.TemporaryDirectory() as tmp:
                    dataset_path, policy_path, decisions_path = write_no_manifest_inputs(tmp, profile)
                    record = json.loads(decisions_path.read_text(encoding="utf-8"))
                    record[field] = value
                    decisions_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
                    with self.assertRaisesRegex(EvaluationError, field):
                        run_evaluation(
                            dataset_path, Path(tmp) / "out", strategies=["R3"],
                            decisions_path=decisions_path, policy_path=policy_path, dry_run=True,
                        )

    def test_frozen_policy_without_manifest_rejects_observed_manifest_hash(self):
        for profile in NO_MANIFEST_MODELS:
            for source in ("top_level", "expected_model_identity", "observed_model_identity", "runtime_meta"):
                with self.subTest(profile=profile, source=source), tempfile.TemporaryDirectory() as tmp:
                    dataset_path, policy_path, decisions_path = write_no_manifest_inputs(tmp, profile)
                    record = json.loads(decisions_path.read_text(encoding="utf-8"))
                    if source == "top_level":
                        record["manifest_sha256"] = "f" * 64
                    else:
                        record[source]["manifest_sha256"] = "f" * 64
                    decisions_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
                    with self.assertRaisesRegex(EvaluationError, "manifest_sha256"):
                        run_evaluation(
                            dataset_path, Path(tmp) / "out", strategies=["R3"],
                            decisions_path=decisions_path, policy_path=policy_path, dry_run=True,
                        )

    def test_frozen_r2_accepts_rule_baseline_record_format_including_explicit_static_routes(self):
        root = Path(__file__).resolve().parents[1]
        cases = json.loads(
            (root / "tests/fixtures/semantic_routing/cases.json").read_text(encoding="utf-8")
        )["cases"]
        cases = [row for row in cases if row["split"] == "test"]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "out"
            r2_path = Path(tmp) / "r2.jsonl"
            records = []
            for row in cases:
                explicit = row["explicit_model"]
                selected = explicit or (FLASH if row["difficulty"] == "easy" else STEP)
                decision_name = (
                    "step5-static" if explicit == STEP else
                    "flash-static" if explicit == FLASH else
                    "flash-simple" if selected == FLASH else "step-hard"
                )
                records.append(native_for_case(
                    row, selected_model=selected, selected_decision=decision_name,
                ))
            r2_path.write_text(
                "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8",
            )
            result = run_evaluation(
                root / "tests/fixtures/semantic_routing/cases.json",
                output,
                split="test",
                strategies=["R2"],
                r2_results_path=r2_path,
                policy_path=root / "config/semantic-routing-policy.json",
                dry_run=True,
            )
            self.assertEqual(result["evaluation_mode"], "frozen_policy")
            self.assertEqual(result["policy"]["validation"], "verified")
            self.assertEqual(result["status_counts"]["R2"]["ok"], 80)
            self.assertFalse(output.exists())

    def test_frozen_r2_rejects_native_semantic_record_format(self):
        root = Path(__file__).resolve().parents[1]
        cases = json.loads(
            (root / "tests/fixtures/semantic_routing/cases.json").read_text(encoding="utf-8")
        )["cases"]
        cases = [row for row in cases if row["split"] == "test"]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "out"
            r2_path = Path(tmp) / "r2.jsonl"
            records = [
                native_for_case(
                    row,
                    entrypoint="step-router-semantic",
                    execution_kind="native_model_runtime_with_mock_upstream",
                )
                for row in cases
            ]
            r2_path.write_text(
                "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8",
            )
            with self.assertRaisesRegex(EvaluationError, "execution_kind"):
                run_evaluation(
                    root / "tests/fixtures/semantic_routing/cases.json",
                    output,
                    split="test",
                    strategies=["R2"],
                    r2_results_path=r2_path,
                    policy_path=root / "config/semantic-routing-policy.json",
                    dry_run=True,
                )
            self.assertFalse(output.exists())

    def test_frozen_r2_accepts_both_explicit_aliases_and_rejects_automatic_semantic_alias(self):
        for explicit_model, alias, decision_name in (
            ("step-5", "step-5-explicit", "step5-static"),
            ("step-3.7-flash", "step-3.7-flash-explicit", "flash-static"),
        ):
            with self.subTest(explicit_model=explicit_model), tempfile.TemporaryDirectory() as tmp:
                case_row = case("a", explicit_model=explicit_model)
                dataset_path = Path(tmp) / "cases.json"
                dataset_path.write_text(json.dumps(dataset([case_row])), encoding="utf-8")
                r2_path = Path(tmp) / "r2.jsonl"
                record = native_for_case(
                    case_row,
                    selected_model=explicit_model,
                    selected_decision=decision_name,
                )
                r2_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
                run = run_evaluation(
                    dataset_path, Path(tmp) / "out", strategies=["R2"],
                    r2_results_path=r2_path, policy_path=write_policy(tmp, dataset_path),
                )
                self.assertEqual(run["policy"]["validation"], "verified")
                self.assertEqual(record["requested_model"], alias)

                record["requested_model"] = "step-router-semantic"
                r2_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(EvaluationError, "requested_model"):
                    run_evaluation(
                        dataset_path, Path(tmp) / "out-semantic", strategies=["R2"],
                        r2_results_path=r2_path, policy_path=write_policy(tmp, dataset_path),
                    )

    def test_frozen_r2_rejects_request_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            case_row = case("a")
            dataset_path = Path(tmp) / "cases.json"
            dataset_path.write_text(json.dumps(dataset([case_row])), encoding="utf-8")
            r2_path = Path(tmp) / "r2.jsonl"
            record = native_for_case(case_row, request_hash="0" * 64)
            r2_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(EvaluationError, "request_hash"):
                run_evaluation(
                    dataset_path, Path(tmp) / "out", strategies=["R2"],
                    r2_results_path=r2_path, policy_path=write_policy(tmp, dataset_path),
                )

    def test_frozen_r2_rejects_missing_identity_as_unverifiable(self):
        for field in ("execution_kind", "requested_model", "source", "request_hash"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                case_row = case("a")
                dataset_path = Path(tmp) / "cases.json"
                dataset_path.write_text(json.dumps(dataset([case_row])), encoding="utf-8")
                r2_path = Path(tmp) / "r2.jsonl"
                record = native_for_case(case_row)
                record.pop(field)
                r2_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(EvaluationError, f"{field}.*unverifiable"):
                    run_evaluation(
                        dataset_path, Path(tmp) / "out", strategies=["R2"],
                        r2_results_path=r2_path, policy_path=write_policy(tmp, dataset_path),
                    )

    def test_frozen_r2_requires_first_repeat_and_exploratory_remains_tolerant(self):
        for value in (1, None):
            with self.subTest(repeat_index=value), tempfile.TemporaryDirectory() as tmp:
                case_row = case("a")
                dataset_path = Path(tmp) / "cases.json"
                dataset_path.write_text(json.dumps(dataset([case_row])), encoding="utf-8")
                r2_path = Path(tmp) / "r2.jsonl"
                record = native_for_case(case_row)
                if value is None:
                    record.pop("repeat_index")
                else:
                    record["repeat_index"] = value
                r2_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(EvaluationError, "repeat_index"):
                    run_evaluation(
                        dataset_path, Path(tmp) / "out-frozen", strategies=["R2"],
                        r2_results_path=r2_path, policy_path=write_policy(tmp, dataset_path),
                    )
                run = run_evaluation(
                    dataset_path, Path(tmp) / "out-exploratory", strategies=["R2"],
                    r2_results_path=r2_path,
                )
                self.assertEqual(run["evaluation_mode"], "exploratory")

    def test_frozen_r2_rejects_source_and_explicit_requested_model_mismatches(self):
        for field, value in (("source", "other-router"), ("requested_model", "step-3.7-flash-explicit")):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                case_row = case("a", explicit_model="step-5")
                dataset_path = Path(tmp) / "cases.json"
                dataset_path.write_text(json.dumps(dataset([case_row])), encoding="utf-8")
                r2_path = Path(tmp) / "r2.jsonl"
                record = native_for_case(case_row, **{field: value})
                r2_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(EvaluationError, field):
                    run_evaluation(
                        dataset_path, Path(tmp) / "out", strategies=["R2"],
                        r2_results_path=r2_path, policy_path=write_policy(tmp, dataset_path),
                    )

    def test_frozen_required_inputs_reject_duplicate_records(self):
        for strategy, input_index in (("R2", 2), ("R3", 1)):
            with self.subTest(strategy=strategy), tempfile.TemporaryDirectory() as tmp:
                paths = write_inputs(tmp, [case("a")])
                path = paths[input_index]
                original = path.read_text(encoding="utf-8")
                path.write_text(original + original, encoding="utf-8")
                kwargs = {"r2_results_path": paths[2]} if strategy == "R2" else {"decisions_path": paths[1]}
                with self.assertRaisesRegex(EvaluationError, "duplicate_id"):
                    run_evaluation(
                        paths[0], Path(tmp) / "out", strategies=[strategy],
                        policy_path=write_policy(tmp, paths[0]), **kwargs,
                    )

    def test_frozen_required_inputs_reject_malformed_json_invalid_and_unknown_ids(self):
        additions = (
            ("{not-json", "invalid_json"),
            (json.dumps({"id": ""}), "missing_or_invalid_id"),
            (json.dumps(decision("unknown")), "unknown_case_id"),
        )
        for strategy, input_index in (("R2", 2), ("R3", 1)):
            for line, reason in additions:
                with self.subTest(strategy=strategy, reason=reason), tempfile.TemporaryDirectory() as tmp:
                    paths = write_inputs(tmp, [case("a")])
                    path = paths[input_index]
                    path.write_text(path.read_text(encoding="utf-8") + line + "\n", encoding="utf-8")
                    kwargs = {"r2_results_path": paths[2]} if strategy == "R2" else {"decisions_path": paths[1]}
                    with self.assertRaisesRegex(EvaluationError, reason):
                        run_evaluation(
                            paths[0], Path(tmp) / "out", strategies=[strategy],
                            policy_path=write_policy(tmp, paths[0]), **kwargs,
                        )

    def test_frozen_decisions_require_zero_repeat_index(self):
        for value in (1, -1, "0", None, True):
            with self.subTest(repeat_index=value), tempfile.TemporaryDirectory() as tmp:
                paths = write_inputs(tmp, [case("a")])
                rows = [json.loads(line) for line in paths[1].read_text(encoding="utf-8").splitlines()]
                rows[0]["repeat_index"] = value
                paths[1].write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(EvaluationError, "repeat_index"):
                    run_evaluation(
                        paths[0], Path(tmp) / "out", strategies=["R3"],
                        decisions_path=paths[1], policy_path=write_policy(tmp, paths[0]),
                    )

    def test_legacy_decision_without_repeat_index_is_unverifiable_only_in_frozen_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_inputs(tmp, [case("a")])
            rows = [json.loads(line) for line in paths[1].read_text(encoding="utf-8").splitlines()]
            rows[0].pop("repeat_index")
            paths[1].write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(EvaluationError, "repeat_index.*unverifiable"):
                run_evaluation(
                    paths[0], Path(tmp) / "out-frozen", strategies=["R3"],
                    decisions_path=paths[1], policy_path=write_policy(tmp, paths[0]),
                )
            run = run_evaluation(
                paths[0], Path(tmp) / "out-exploratory", strategies=["R3"], decisions_path=paths[1],
            )
            self.assertEqual(run["evaluation_mode"], "exploratory")

    def test_frozen_independent_strategies_ignore_malformed_irrelevant_inputs(self):
        for strategy in ("R0", "R1", "R2", "R3"):
            with self.subTest(strategy=strategy), tempfile.TemporaryDirectory() as tmp:
                paths = write_inputs(tmp, [case("a")])
                kwargs = {}
                if strategy == "R2":
                    paths[1].write_text("{not-json\n", encoding="utf-8")
                    kwargs["r2_results_path"] = paths[2]
                elif strategy == "R3":
                    paths[2].write_text("{not-json\n", encoding="utf-8")
                    kwargs["decisions_path"] = paths[1]
                else:
                    paths[1].write_text("{not-json\n", encoding="utf-8")
                    paths[2].write_text("{not-json\n", encoding="utf-8")
                    kwargs = {"decisions_path": paths[1], "r2_results_path": paths[2]}
                run = run_evaluation(
                    paths[0], Path(tmp) / "out", strategies=[strategy],
                    policy_path=write_policy(tmp, paths[0]), **kwargs,
                )
                self.assertEqual(run["failures"], [])

    def test_exploratory_mode_retains_tolerance_for_ambiguous_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_inputs(tmp, [case("a")])
            original = paths[1].read_text(encoding="utf-8")
            rows = [json.loads(line) for line in original.splitlines()]
            rows[0]["repeat_index"] = 1
            legacy = dict(rows[0], id="legacy")
            legacy.pop("repeat_index")
            paths[1].write_text(
                json.dumps(rows[0]) + "\n" + original + "{not-json\n" + json.dumps(legacy) + "\n",
                encoding="utf-8",
            )
            run = run_evaluation(
                paths[0], Path(tmp) / "out", strategies=["R3"], decisions_path=paths[1],
            )
            self.assertEqual(run["evaluation_mode"], "exploratory")
            self.assertEqual(run["policy"]["validation"], "not_requested")
            reason_prefixes = {failure["reason"].split(":", 1)[0] for failure in run["failures"]}
            self.assertTrue({"duplicate_id", "invalid_json", "unknown_case_id"} <= reason_prefixes)

    def test_dry_run_and_real_evaluation_reject_the_same_invalid_inputs(self):
        for dry_run in (True, False):
            with self.subTest(dry_run=dry_run), tempfile.TemporaryDirectory() as tmp:
                paths = write_inputs(tmp, [case("a")])
                rows = [json.loads(line) for line in paths[1].read_text(encoding="utf-8").splitlines()]
                rows[0]["repeat_index"] = 1
                paths[1].write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
                output = Path(tmp) / "out"
                with self.assertRaisesRegex(EvaluationError, "repeat_index"):
                    run_evaluation(
                        paths[0], output, strategies=["R3"], decisions_path=paths[1],
                        policy_path=write_policy(tmp, paths[0]), dry_run=dry_run,
                    )
                self.assertFalse(output.exists())

    def test_frozen_policy_accepts_served_short_model_id_but_not_other_repository(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_inputs(tmp, [case("a")])
            policy = frozen_policy(paths[0])
            policy["model"]["id"] = "vendor/synthetic-decision-model"
            rows = [json.loads(line) for line in paths[1].read_text(encoding="utf-8").splitlines()]
            rows[0]["model_id"] = "synthetic-decision-model"
            paths[1].write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            run = run_evaluation(
                paths[0], Path(tmp) / "out-short", strategies=["R3"],
                decisions_path=paths[1], policy_path=write_policy(tmp, paths[0], policy),
            )
            self.assertEqual(run["policy"]["validation"], "verified")

            rows[0]["model_id"] = "other/synthetic-decision-model"
            paths[1].write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            with self.assertRaisesRegex(EvaluationError, "model_id"):
                run_evaluation(
                    paths[0], Path(tmp) / "out-other", strategies=["R3"],
                    decisions_path=paths[1], policy_path=write_policy(tmp, paths[0], policy),
                )

    def test_frozen_policy_rejects_prompt_template_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_inputs(tmp, [case("a")])
            policy = frozen_policy(paths[0])
            policy["decision"]["instructions"] = "Different question"
            with self.assertRaisesRegex(EvaluationError, "prompt_sha256"):
                run_evaluation(
                    paths[0], Path(tmp) / "out", strategies=["R3"],
                    decisions_path=paths[1], policy_path=write_policy(tmp, paths[0], policy),
                )

    def test_frozen_policy_rejects_missing_or_mismatched_record_prompt_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_inputs(tmp, [case("a")])
            original = [json.loads(line) for line in paths[1].read_text(encoding="utf-8").splitlines()]
            for value in (None, "0" * 64):
                with self.subTest(prompt_hash=value):
                    rows = [dict(original[0])]
                    if value is None:
                        rows[0].pop("prompt_hash")
                    else:
                        rows[0]["prompt_hash"] = value
                    paths[1].write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                    with self.assertRaisesRegex(EvaluationError, "prompt_hash"):
                        run_evaluation(
                            paths[0], Path(tmp) / f"out-{value}", strategies=["R3"],
                            decisions_path=paths[1], policy_path=write_policy(tmp, paths[0]),
                        )

    def test_frozen_rule_simple_review_requires_threshold_used_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_inputs(tmp, [case("a")])
            policy = frozen_policy(paths[0])
            policy["strategies"]["R4"].update({
                "mode": "rule_simple_review", "confidence_threshold": 0.8,
            })
            policy["strategies"]["R4"].pop("threshold_used")
            with self.assertRaisesRegex(EvaluationError, "threshold_used"):
                run_evaluation(
                    paths[0], Path(tmp) / "out", strategies=["R4"],
                    decisions_path=paths[1], r2_results_path=paths[2],
                    hybrid_mode="rule_simple_review", confidence_threshold=0.8,
                    policy_path=write_policy(tmp, paths[0], policy),
                )

    def test_frozen_policy_rejects_dataset_hash_and_version_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_inputs(tmp, [case("a"), case("b", split="test")])
            for field, value in (("sha256", "0" * 64), ("version", "other-v1")):
                with self.subTest(field=field):
                    policy = frozen_policy(paths[0])
                    policy["dataset"][field] = value
                    output = Path(tmp) / f"out-{field}"
                    with self.assertRaisesRegex(EvaluationError, field):
                        run_evaluation(
                            paths[0], output, split="test", strategies=["R0"],
                            policy_path=write_policy(tmp, paths[0], policy),
                        )
                    self.assertFalse(output.exists())

    def test_frozen_policy_rejects_decision_identity_and_prompt_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_inputs(tmp, [case("a")])
            mismatches = {
                "model_id": "other-model",
                "revision": "other-revision",
                "model_sha256": "b" * 64,
                "question_profile": "other-profile",
                "input_view": "all-messages",
            }
            for field, value in mismatches.items():
                with self.subTest(field=field):
                    rows = [json.loads(line) for line in paths[1].read_text(encoding="utf-8").splitlines()]
                    rows[0] = decision("a")
                    rows[0][field] = value
                    paths[1].write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                    with self.assertRaisesRegex(EvaluationError, field):
                        run_evaluation(
                            paths[0], Path(tmp) / f"out-{field}", strategies=["R3"],
                            decisions_path=paths[1], policy_path=write_policy(tmp, paths[0]),
                        )

    def test_frozen_policy_rejects_missing_required_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_inputs(tmp, [case("a")])
            for section, field in (
                ("model", "id"), ("model", "revision"), ("model", "model_sha256"),
                ("decision", "question_profile"), ("decision", "input_view"),
            ):
                with self.subTest(section=section, field=field):
                    policy = frozen_policy(paths[0])
                    policy[section].pop(field)
                    with self.assertRaisesRegex(EvaluationError, field):
                        run_evaluation(
                            paths[0], Path(tmp) / f"out-{section}-{field}", strategies=["R3"],
                            decisions_path=paths[1], policy_path=write_policy(tmp, paths[0], policy),
                        )
            rows = [json.loads(line) for line in paths[1].read_text(encoding="utf-8").splitlines()]
            rows[0].pop("model_sha256")
            paths[1].write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            with self.assertRaisesRegex(EvaluationError, "model_sha256"):
                run_evaluation(
                    paths[0], Path(tmp) / "out-record", strategies=["R3"],
                    decisions_path=paths[1], policy_path=write_policy(tmp, paths[0]),
                )

    def test_frozen_policy_rejects_r3_mapping_mismatch_for_r3_and_r4(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_inputs(tmp, [case("a")])
            policy = frozen_policy(paths[0])
            policy["strategies"]["R3"]["mapping"]["easy"] = STEP
            for strategy in ("R3", "R4"):
                with self.subTest(strategy=strategy):
                    with self.assertRaisesRegex(EvaluationError, "R3.*mapping"):
                        run_evaluation(
                            paths[0], Path(tmp) / f"out-{strategy}", strategies=[strategy],
                            decisions_path=paths[1], policy_path=write_policy(tmp, paths[0], policy),
                        )

    def test_frozen_policy_rejects_r4_mode_and_effective_threshold_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_inputs(tmp, [case("a")])
            with self.assertRaisesRegex(EvaluationError, "R4.*mode"):
                run_evaluation(
                    paths[0], Path(tmp) / "out-mode", strategies=["R4"],
                    decisions_path=paths[1], r2_results_path=paths[2],
                    hybrid_mode="rule_simple_review", policy_path=write_policy(tmp, paths[0]),
                )
            policy = frozen_policy(paths[0])
            policy["strategies"]["R4"].update({
                "mode": "rule_simple_review", "threshold_used": True, "confidence_threshold": 0.75,
            })
            with self.assertRaisesRegex(EvaluationError, "threshold"):
                run_evaluation(
                    paths[0], Path(tmp) / "out-threshold", strategies=["R4"],
                    decisions_path=paths[1], r2_results_path=paths[2],
                    hybrid_mode="rule_simple_review", confidence_threshold=0.8,
                    policy_path=write_policy(tmp, paths[0], policy),
                )
            run = run_evaluation(
                paths[0], Path(tmp) / "out-valid-threshold", strategies=["R4"],
                decisions_path=paths[1], r2_results_path=paths[2],
                hybrid_mode="rule_simple_review", confidence_threshold=0.75,
                policy_path=write_policy(tmp, paths[0], policy),
            )
            self.assertEqual(run["policy"]["validation"], "verified")

    def test_frozen_r0_r1_does_not_require_model_inputs_or_other_strategies(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_inputs(tmp, [case("a")])
            policy = frozen_policy(paths[0])
            policy.pop("model")
            policy.pop("decision")
            for strategy in ("R2", "R3", "R4"):
                policy["strategies"].pop(strategy)
            run = run_evaluation(
                paths[0], Path(tmp) / "out", strategies=["R0", "R1"],
                hybrid_mode="rule_simple_review", confidence_threshold=0.1,
                policy_path=write_policy(tmp, paths[0], policy),
            )
            self.assertEqual(run["evaluation_mode"], "frozen_policy")
            self.assertTrue(run["tuning"]["frozen_from_recorded_args"])
            self.assertEqual(run["missing_records"], {"decisions": ["a"], "r2_results": ["a"]})

    def test_frozen_r2_does_not_require_semantic_model_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_inputs(tmp, [case("a")])
            policy = frozen_policy(paths[0])
            policy.pop("model")
            policy.pop("decision")
            run = run_evaluation(
                paths[0], Path(tmp) / "out", strategies=["R2"], r2_results_path=paths[2],
                policy_path=write_policy(tmp, paths[0], policy),
            )
            self.assertEqual(run["evaluation_mode"], "frozen_policy")
            self.assertEqual(run["args"]["strategies"], ["R2"])

    def test_frozen_r3_does_not_require_native_observations(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_inputs(tmp, [case("a")])
            policy = frozen_policy(paths[0])
            policy["strategies"].pop("R4")
            run = run_evaluation(
                paths[0], Path(tmp) / "out", strategies=["R3"], decisions_path=paths[1],
                policy_path=write_policy(tmp, paths[0], policy),
            )
            self.assertEqual(run["evaluation_mode"], "frozen_policy")

    def test_frozen_r4_protect_only_does_not_require_native_observations(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_inputs(tmp, [case("a")])
            run = run_evaluation(
                paths[0], Path(tmp) / "out", strategies=["R4"], decisions_path=paths[1],
                hybrid_mode="protect_only", policy_path=write_policy(tmp, paths[0]),
            )
            self.assertEqual(run["evaluation_mode"], "frozen_policy")
            self.assertEqual(run["policy"]["validation"], "verified")

    def test_frozen_observation_strategies_reject_missing_required_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_inputs(tmp, [case("a")])
            cases = (
                (["R2"], {}, "r2_results"),
                (["R3"], {"decisions_path": None}, "decisions"),
                (["R4"], {"decisions_path": paths[1], "hybrid_mode": "rule_simple_review"}, "r2_results"),
            )
            for strategies, kwargs, field in cases:
                with self.subTest(strategies=strategies, field=field):
                    policy = frozen_policy(paths[0])
                    if strategies == ["R4"]:
                        policy["strategies"]["R4"].update({
                            "mode": "rule_simple_review", "threshold_used": True,
                            "confidence_threshold": 0.8,
                        })
                    with self.assertRaisesRegex(EvaluationError, field):
                        run_evaluation(
                            paths[0], Path(tmp) / f"out-{'-'.join(strategies)}-{field}",
                            strategies=strategies, policy_path=write_policy(tmp, paths[0], policy), **kwargs,
                        )

    def test_frozen_policy_rejects_incomplete_selected_observation_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_inputs(tmp, [case("a"), case("b")])
            paths[1].write_text(
                (paths[1].read_text(encoding="utf-8").splitlines()[0] + "\n"), encoding="utf-8"
            )
            paths[2].write_text(
                (paths[2].read_text(encoding="utf-8").splitlines()[0] + "\n"), encoding="utf-8"
            )
            for strategy, kwargs, field in (
                ("R2", {"r2_results_path": paths[2]}, "r2_results"),
                ("R3", {"decisions_path": paths[1]}, "decisions"),
            ):
                with self.subTest(strategy=strategy):
                    with self.assertRaisesRegex(EvaluationError, field):
                        run_evaluation(
                            paths[0], Path(tmp) / f"out-{strategy}", strategies=[strategy],
                            policy_path=write_policy(tmp, paths[0]), **kwargs,
                        )

    def test_exploratory_run_remains_compatible_and_does_not_claim_frozen(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_inputs(tmp, [case("a")])
            rows = [json.loads(line) for line in paths[1].read_text(encoding="utf-8").splitlines()]
            rows[0].pop("model_sha256")
            paths[1].write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            run = run_evaluation(
                paths[0], Path(tmp) / "out", strategies=["R3"], decisions_path=paths[1],
                hybrid_mode="protect_else_semantic", confidence_threshold=0.73,
            )
            self.assertEqual(run["evaluation_mode"], "exploratory")
            self.assertFalse(run["tuning"]["frozen_from_recorded_args"])
            self.assertIsNone(run["tuning"]["test_set_tuning_performed"])
            self.assertEqual(run["policy"]["validation"], "not_requested")


class OutputTests(unittest.TestCase):
    def test_offline_run_writes_all_artifacts_and_records_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_inputs(tmp, [case("a"), case("b", split="test", difficulty="hard")])
            output = Path(tmp) / "out"
            policy = write_policy(tmp, paths[0])
            run = run_evaluation(
                paths[0], output, decisions_path=paths[1], r2_results_path=paths[2],
                strategies=["R0", "R1", "R2", "R3", "R4"], run_id="fixed", seed=17,
                policy_path=policy,
            )

            expected = {
                "run.json", "predictions.jsonl", "metrics.json", "comparison.csv",
                "confusion_matrix.csv", "latency.csv", "analysis.md",
            }
            self.assertEqual({path.name for path in output.iterdir()}, expected)
            self.assertEqual(run["provenance"]["native_integration"], False)
            self.assertEqual(run["dataset"]["dataset_version"], "unit-test-v1")
            self.assertEqual(run["evaluation_mode"], "frozen_policy")
            self.assertEqual(run["policy"]["validation"], "verified")
            self.assertTrue(run["tuning"]["frozen_from_recorded_args"])
            self.assertIsNone(run["tuning"]["test_set_tuning_performed"])
            self.assertEqual(set(run["input_hashes"]), {"dataset", "decisions", "r2_results", "policy"})
            self.assertEqual(run["policy"]["policy_revision"], "test-v1")
            self.assertTrue(all(len(value) == 64 for value in run["input_hashes"].values() if value))
            predictions = [json.loads(line) for line in (output / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(predictions), 10)
            self.assertTrue(all({"case", "strategy", "provenance", "selected_model", "decision",
                                 "semantic_difficulty", "semantic_confidence", "status",
                                 "latency_ms", "reason"} <= set(row) for row in predictions))
            with (output / "comparison.csv").open(encoding="utf-8", newline="") as handle:
                self.assertGreater(len(list(csv.DictReader(handle))), 0)
            analysis = (output / "analysis.md").read_text(encoding="utf-8")
            self.assertIn("offline", analysis.lower())
            for metric in (
                "step5_preferred_to_flash_rate", "unsafe_downgrade_rate",
                "over_routing_rate", "easy_over_routing_rate", "both_acceptable_selection",
            ):
                self.assertIn(metric, analysis)
            written_metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
            routing = written_metrics["strategies"]["R0"]["model_routing"]
            self.assertIn("step5_preferred_to_flash_rate", routing)
            self.assertIn("unsafe_downgrade_rate", routing)
            self.assertIn("both_acceptable_selection", routing)
            self.assertIn("unsafe_downgrade", routing)
            self.assertIn("flash_unacceptable_downgrade", routing)
            self.assertIn("flash_only_acceptable", routing["over_routing"])
            self.assertIn("flash_only_easy", routing["over_routing"])

    def test_outputs_are_deterministic_except_generated_timestamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_inputs(tmp, [case("a"), case("b", difficulty="hard")])
            outputs = []
            output = Path(tmp) / "out"
            for name in ("one", "two"):
                run_evaluation(
                    paths[0], output, decisions_path=paths[1], r2_results_path=paths[2],
                    strategies=["R0", "R3", "R4"], run_id="fixed", seed=17,
                    hybrid_mode="rule_simple_review", confidence_threshold=0.75,
                )
                destination = Path(tmp) / name
                output.rename(destination)
                outputs.append(destination)
            for artifact in ("predictions.jsonl", "metrics.json", "comparison.csv",
                             "confusion_matrix.csv", "latency.csv", "analysis.md"):
                self.assertEqual((outputs[0] / artifact).read_bytes(), (outputs[1] / artifact).read_bytes())
            runs = [json.loads((path / "run.json").read_text(encoding="utf-8")) for path in outputs]
            for value in runs:
                value.pop("generated_at")
            self.assertEqual(runs[0], runs[1])

    def test_dry_run_validates_but_does_not_create_output_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_inputs(tmp, [case("a")])
            output = Path(tmp) / "out"
            result = run_evaluation(paths[0], output, dry_run=True, run_id="fixed")
            self.assertTrue(result["dry_run"])
            self.assertFalse(output.exists())

    def test_r2_and_r3_are_unavailable_without_observation_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset_path = Path(tmp) / "cases.json"
            dataset_path.write_text(json.dumps(dataset([case("a")])), encoding="utf-8")
            result = evaluate(dataset([case("a")]), strategies=["R2", "R3"])
            self.assertEqual(result["metrics"]["strategies"]["R2"]["status_counts"]["unavailable"], 1)
            self.assertEqual(result["metrics"]["strategies"]["R3"]["status_counts"]["unavailable"], 1)
            self.assertTrue(all(row["selected_model"] is None for row in result["predictions"]))

    def test_missing_records_and_unknown_ids_are_reported(self):
        result = evaluate(
            dataset([case("a"), case("b")]),
            decisions=[decision("unknown")],
            r2_results=[],
            strategies=["R2", "R3"],
        )
        self.assertTrue(result["input_failures"])
        self.assertEqual(result["missing_records"]["decisions"], ["a", "b"])
        self.assertEqual(result["missing_records"]["r2_results"], ["a", "b"])
        for strategy in ("R2", "R3"):
            self.assertEqual(result["metrics"]["strategies"][strategy]["status_counts"]["unavailable"], 2)
            self.assertEqual(result["metrics"]["strategies"][strategy]["status_counts"]["not_executed"], 0)

    def test_existing_empty_output_directory_can_be_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_inputs(tmp, [case("a")])
            output = Path(tmp) / "out"
            output.mkdir()
            run_evaluation(paths[0], output, strategies=["R0"], run_id="fixed")
            self.assertTrue((output / "run.json").is_file())

    def test_r2_is_not_inferred_from_semantic_decisions(self):
        result = evaluate(
            dataset([case("a")]),
            decisions=[decision("a", difficulty="easy")],
            strategies=["R2"],
        )
        row = result["predictions"][0]
        self.assertEqual(row["status"], "unavailable")
        self.assertIsNone(row["selected_model"])

    def test_cli_supports_required_arguments_and_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_inputs(tmp, [case("a")])
            output = Path(tmp) / "cli-out"
            script = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_semantic_routing.py"
            command = [
                sys.executable, str(script), "--dataset", str(paths[0]), "--output-dir", str(output),
                "--split", "development", "--strategies", "R0,R1,R2,R3,R4",
                "--decisions", str(paths[1]), "--r2-results", str(paths[2]),
                "--hybrid-mode", "rule_simple_review", "--confidence-threshold", "0.75",
                "--seed", "17", "--run-id", "cli-test", "--dry-run",
            ]
            completed = subprocess.run(command, cwd=Path(__file__).resolve().parents[1],
                                       capture_output=True, text=True, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            summary = json.loads(completed.stdout)
            self.assertTrue(summary["dry_run"])
            self.assertEqual(summary["evaluation_mode"], "exploratory")
            self.assertFalse(output.exists())
