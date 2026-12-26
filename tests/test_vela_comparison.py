from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from scripts.compare_vela_kai import main as comparison_main
from step_router.semantic_evaluation.vela_comparison import build_comparison


FLASH = "step-3.7-flash"
STEP = "step-5"


def case(case_id, **overrides):
    row = {
        "id": case_id,
        "family_id": "family-1",
        "language": "en",
        "category": "coding",
        "messages": [{"role": "user", "content": f"Synthetic {case_id}"}],
        "tools": [],
        "difficulty": "easy",
        "preferred_model": FLASH,
        "acceptable_models": [FLASH],
        "requires_history": False,
        "active_tool_loop": False,
        "label_confidence": "high",
        "rationale": "Synthetic comparison test case.",
        "source": "unit-test",
        "split": "test",
        "tags": ["code_natural_language"],
        "explicit_model": None,
    }
    row.update(overrides)
    return row


def dataset(cases):
    return {
        "schema_version": 1,
        "dataset_version": "comparison-unit-test-v1",
        "source": "synthetic-unit-test",
        "seed": 17,
        "cases": cases,
    }


def decision(case_id, difficulty, latency_ms=10.0, repeat_index=0, **overrides):
    row = {
        "id": case_id,
        "status": "ok",
        "difficulty": difficulty,
        "confidence": 0.9,
        "latency_ms": latency_ms,
        "server_forward_ms": latency_ms,
        "repeat_index": repeat_index,
    }
    row.update(overrides)
    return row


def native(case_id, selected_model, latency_ms=5.0, repeat_index=0, **overrides):
    row = {
        "id": case_id,
        "status": "ok",
        "selected_model": selected_model,
        "selected_decision": "flash-simple" if selected_model == FLASH else "step-hard",
        "source": "native-router-unit-test",
        "latency_ms": latency_ms,
        "repeat_index": repeat_index,
    }
    row.update(overrides)
    return row


def sample_inputs():
    cases = [
        case("a", family_id="family-1", language="zh"),
        case("b", family_id="family-1", difficulty="hard", preferred_model=STEP, acceptable_models=[STEP]),
        case("c", family_id="family-2", language="mixed", difficulty="medium", preferred_model=STEP,
             acceptable_models=[STEP, FLASH]),
        case("d", family_id="family-2", category="text", explicit_model=FLASH),
        case("e", family_id="family-3", language="zh", category="debugging", difficulty="hard",
             preferred_model=STEP, acceptable_models=[STEP]),
    ]
    kai = [
        decision("a", "easy", 10), decision("b", "hard", 20), decision("c", "medium", 30),
        decision("d", "easy", 40), decision("e", "easy", 50),
    ]
    vela = [
        decision("a", "easy", 11), decision("b", "easy", 21), decision("c", "easy", 31),
        decision("d", "hard", 41), decision("e", "hard", 51),
    ]
    r2 = [
        native("a", FLASH, 2), native("b", STEP, 3), native("c", FLASH, 4),
        native("d", FLASH, 5), native("e", STEP, 6),
    ]
    kai_native = [
        native("a", FLASH, 3), native("b", FLASH, 4), native("c", STEP, 5),
        native("d", FLASH, 6), native("e", STEP, 7),
    ]
    vela_native = [
        native("a", FLASH, 4), native("b", STEP, 5), native("c", FLASH, 6),
        native("d", STEP, 7), native("e", STEP, 8),
    ]
    return dataset(cases), r2, kai, vela, kai_native, vela_native


def pico_inputs(source):
    pico = [
        decision("a", "easy", server_forward_ms=2.0),
        decision("b", "hard", server_forward_ms=2.0),
        decision("c", "hard", server_forward_ms=2.0),
        decision("d", "easy", server_forward_ms=2.0),
        decision("e", "easy", server_forward_ms=2.0),
    ]
    _, _, kai, _, kai_native, _ = sample_inputs()
    pico_native = [dict(row, latency_ms=5.0) for row in kai_native]
    return pico, pico_native


class VelaComparisonTests(unittest.TestCase):
    def test_five_controls_use_repeat_zero_and_standalone_difficulty_metrics(self):
        source, r2, kai, vela, kai_native, vela_native = sample_inputs()
        kai.append(decision("a", "hard", 999, repeat_index=1))
        result = build_comparison(
            source, r2, kai, vela, kai_native, vela_native, resamples=20, seed=17,
        )
        self.assertEqual(result["metadata"]["quality_repeat_index"], 0)
        self.assertEqual(result["metadata"]["case_count"], 5)
        self.assertEqual(result["metadata"]["family_count"], 3)
        self.assertEqual(list(result["controls"]), [
            "r2_native_rules", "kai_standalone", "kai_native_semantic_router",
            "vela_standalone", "vela_native_semantic_router",
        ])
        kai_metrics = result["controls"]["kai_standalone"]
        self.assertEqual(kai_metrics["quality_case_count"], 5)
        self.assertEqual(kai_metrics["preferred_accuracy"], {"numerator": 4, "denominator": 5, "rate": 0.8})
        self.assertEqual(kai_metrics["acceptable_routing_rate"], {"numerator": 4, "denominator": 5, "rate": 0.8})
        self.assertEqual(kai_metrics["difficulty"]["accuracy"], 4 / 5)
        self.assertEqual(kai_metrics["difficulty"]["confusion_matrix"]["hard"]["easy"], 1)
        self.assertEqual(result["controls"]["vela_standalone"]["difficulty"]["accuracy"], 2 / 5)
        self.assertIsNone(result["controls"]["kai_native_semantic_router"]["difficulty"])

    def test_automatic_only_excludes_explicit_cases_from_every_quality_count(self):
        inputs = sample_inputs()
        result = build_comparison(*inputs, automatic_only=True, resamples=10, seed=17)
        self.assertEqual(result["metadata"]["case_count"], 4)
        self.assertEqual(result["metadata"]["excluded_explicit_case_count"], 1)
        for control in result["controls"].values():
            self.assertEqual(control["quality_case_count"], 4)
            self.assertEqual(control["model_routing"]["preferred_agreement"]["denominator"], 4)

    def test_shared_family_bootstrap_is_paired_deterministic_and_counted(self):
        inputs = sample_inputs()
        first = build_comparison(*inputs, resamples=25, seed=17)
        second = build_comparison(*inputs, resamples=25, seed=17)
        paired = first["paired_bootstrap"]["kai_standalone_vs_vela_standalone"]
        preferred = paired["preferred_agreement"]
        self.assertEqual(preferred["difference"], 0.4)
        self.assertEqual(preferred["case_count"], 5)
        self.assertEqual(preferred["family_count"], 3)
        self.assertEqual(preferred["paired_case_count"], 5)
        self.assertEqual(preferred["metric_case_count"], 5)
        self.assertEqual(preferred["valid_resamples"], 25)
        self.assertTrue(preferred["shared_resampling_indices_across_strategies_and_metrics"])
        self.assertEqual(preferred["implementation"], "scripts/bootstrap_semantic_metrics.py")
        self.assertEqual(first["paired_bootstrap"], second["paired_bootstrap"])
        self.assertIn("vela_native_semantic_router_vs_r2_native_rules", first["paired_bootstrap"])

    def test_bootstrap_reports_effective_paired_and_metric_family_counts(self):
        source, r2, kai, vela, kai_native, vela_native = sample_inputs()
        kai[-1] = decision("e", None, status="timeout", confidence=None)
        result = build_comparison(source, r2, kai, vela, kai_native, vela_native, resamples=5, seed=17)
        preferred = result["paired_bootstrap"]["kai_standalone_vs_vela_standalone"]["preferred_agreement"]
        self.assertEqual(preferred["family_count"], 3)
        self.assertEqual(preferred["paired_case_count"], 4)
        self.assertEqual(preferred["paired_family_count"], 2)
        self.assertEqual(preferred["metric_case_count"], 4)
        self.assertEqual(preferred["metric_family_count"], 2)

    def test_route_migrations_and_correctness_transitions_include_case_metadata(self):
        result = build_comparison(*sample_inputs(), resamples=10, seed=17)
        migration = result["route_migrations"]["kai_standalone_to_vela_standalone"]
        self.assertEqual(migration["matrix"], {
            STEP: {STEP: 0, FLASH: 2},
            FLASH: {STEP: 2, FLASH: 1},
        })
        self.assertEqual(migration["paired_case_count"], 5)
        transitions = result["transitions"]["standalone"]
        self.assertEqual([row["id"] for row in transitions["kai_correct_vela_wrong"]], ["b", "c", "d"])
        self.assertEqual([row["id"] for row in transitions["kai_wrong_vela_correct"]], ["e"])
        row = transitions["kai_correct_vela_wrong"][0]
        self.assertEqual(row["family_id"], "family-1")
        self.assertEqual(row["language"], "en")
        self.assertEqual(row["preferred_model"], STEP)
        self.assertEqual(row["kai_selected_model"], STEP)
        self.assertEqual(row["vela_selected_model"], FLASH)
        self.assertEqual(row["transition"], "step-5->step-3.7-flash")
        native = result["transitions"]["native_semantic_router"]
        self.assertEqual([row["id"] for row in native["kai_wrong_vela_correct"]], ["b"])

    def test_language_coding_slices_and_standalone_native_agreement(self):
        result = build_comparison(*sample_inputs(), resamples=10, seed=17)
        slices = result["slices"]
        self.assertEqual(slices["language:zh"]["case_count"], 2)
        self.assertEqual(slices["language:en"]["case_count"], 2)
        self.assertEqual(slices["language:mixed"]["case_count"], 1)
        self.assertEqual(slices["coding"]["case_count"], 3)
        self.assertEqual(slices["coding"]["controls"]["kai_standalone"]["preferred_accuracy"]["denominator"], 3)
        agreement = result["standalone_native_route_agreement"]
        self.assertEqual(agreement["kai"], {
            "numerator": 3, "denominator": 5, "rate": 3 / 5,
            "disagreements": 2, "paired_case_count": 5,
        })
        self.assertEqual(agreement["vela"]["numerator"], 4)

    def test_performance_uses_all_repeats_but_never_inflates_quality(self):
        source, r2, kai, vela, kai_native, vela_native = sample_inputs()
        for rows, base in ((kai, 100), (vela, 200), (r2, 10), (kai_native, 20), (vela_native, 30)):
            for row in list(rows):
                rows.append({**row, "repeat_index": 1, "latency_ms": row["latency_ms"] + base})
        result = build_comparison(source, r2, kai, vela, kai_native, vela_native, resamples=10, seed=17)
        performance = result["performance"]
        self.assertEqual(performance["model_only_forward"]["kai"]["sample_count"], 10)
        self.assertEqual(performance["model_only_forward"]["vela"]["sample_count"], 10)
        self.assertEqual(performance["native_e2e"]["kai"]["sample_count"], 10)
        self.assertEqual(performance["native_e2e"]["vela"]["sample_count"], 10)
        self.assertEqual(performance["paired_native_minus_r2"]["kai"]["paired_observation_count"], 10)
        self.assertEqual(performance["paired_vela_minus_kai"]["standalone"]["paired_observation_count"], 10)
        self.assertEqual(performance["paired_vela_minus_kai"]["native_e2e"]["paired_observation_count"], 10)
        self.assertEqual(result["controls"]["kai_standalone"]["quality_case_count"], 5)
        self.assertEqual(result["controls"]["kai_standalone"]["model_routing"]["preferred_agreement"]["denominator"], 5)

    def test_performance_separates_success_failure_and_missing_observations(self):
        source, r2, kai, vela, kai_native, vela_native = sample_inputs()
        baseline = build_comparison(source, r2, kai, vela, kai_native, vela_native, resamples=5, seed=17)
        kai.extend([
            decision("a", "easy", 10, repeat_index=1, server_forward_ms=10),
            decision("b", "hard", 5000, repeat_index=1, status="timeout", confidence=None, server_forward_ms=None),
            decision("c", "medium", 30, repeat_index=1, server_forward_ms=None),
        ])
        kai_native.extend([
            native("a", FLASH, 10, repeat_index=1),
            native("b", STEP, 5000, repeat_index=1, status="timeout"),
            native("c", STEP, None, repeat_index=1),
        ])
        result = build_comparison(source, r2, kai, vela, kai_native, vela_native, resamples=5, seed=17)
        forward = result["performance"]["model_only_forward"]["kai"]
        self.assertEqual(forward["success_count"], 6)
        self.assertEqual(forward["failure_count"], 1)
        self.assertEqual(forward["missing_observation_count"], 1)
        self.assertAlmostEqual(forward["mean"], 160 / 6)
        self.assertEqual(forward["p95"], 47.5)
        self.assertEqual(forward["failure_latency"]["sample_count"], 1)
        self.assertEqual(forward["failure_latency"]["mean"], 5000.0)
        native_e2e = result["performance"]["native_e2e"]["kai"]
        self.assertEqual(native_e2e["success_count"], 6)
        self.assertEqual(native_e2e["failure_count"], 1)
        self.assertEqual(native_e2e["missing_observation_count"], 1)
        self.assertAlmostEqual(native_e2e["mean"], 35 / 6)
        self.assertEqual(native_e2e["failure_latency"]["mean"], 5000.0)
        self.assertEqual(result["controls"], baseline["controls"])
        self.assertEqual(result["paired_bootstrap"], baseline["paired_bootstrap"])

    def test_missing_repeat_records_are_counted_separately(self):
        source, r2, kai, vela, kai_native, vela_native = sample_inputs()
        kai.append(decision("a", "easy", 10, repeat_index=1))
        kai_native.append(native("a", FLASH, 10, repeat_index=1))
        result = build_comparison(source, r2, kai, vela, kai_native, vela_native, resamples=5, seed=17)
        self.assertEqual(result["performance"]["model_only_forward"]["kai"]["missing_observation_count"], 0)
        self.assertEqual(result["performance"]["model_only_forward"]["vela"]["missing_observation_count"], 1)
        self.assertEqual(result["performance"]["native_e2e"]["kai"]["missing_observation_count"], 0)
        self.assertEqual(result["performance"]["native_e2e"]["vela"]["missing_observation_count"], 1)
        for scope in ("standalone", "native_e2e"):
            paired = result["performance"]["paired_vela_minus_kai"][scope]
            self.assertEqual(paired["success_count"], 5)
            self.assertEqual(paired["failure_count"], 0)
            self.assertEqual(paired["missing_observation_count"], 1)
            self.assertEqual(paired["paired_observation_count"], 5)

    def test_paired_latency_uses_only_shared_valid_successes(self):
        source, r2, kai, vela, kai_native, vela_native = sample_inputs()
        baseline = build_comparison(source, r2, kai, vela, kai_native, vela_native, resamples=5, seed=17)
        kai.extend([
            decision("a", "easy", 10, repeat_index=1),
            decision("b", "hard", 5000, repeat_index=1, status="timeout", confidence=None),
            decision("c", "medium", 30, repeat_index=1),
            decision("d", "easy", 40, repeat_index=1),
            decision("e", "easy", 50, repeat_index=1),
        ])
        vela.extend([
            decision("a", "easy", 20, repeat_index=1),
            decision("b", "easy", 21, repeat_index=1),
            decision("c", "easy", 5000, repeat_index=1, status="timeout", confidence=None),
            decision("d", "hard", 41, repeat_index=1, server_forward_ms=None),
            decision("e", "hard", 60, repeat_index=1),
        ])
        kai_native.extend([
            native("a", FLASH, 10, repeat_index=1),
            native("b", FLASH, 5000, repeat_index=1, status="timeout"),
            native("c", STEP, 30, repeat_index=1),
            native("d", FLASH, 40, repeat_index=1),
            native("e", STEP, 50, repeat_index=1),
        ])
        vela_native.extend([
            native("a", FLASH, 20, repeat_index=1),
            native("b", STEP, 21, repeat_index=1),
            native("c", FLASH, 5000, repeat_index=1, status="timeout"),
            native("d", STEP, None, repeat_index=1),
            native("e", STEP, 60, repeat_index=1),
        ])
        result = build_comparison(source, r2, kai, vela, kai_native, vela_native, resamples=5, seed=17)
        for scope in ("standalone", "native_e2e"):
            paired = result["performance"]["paired_vela_minus_kai"][scope]
            self.assertEqual(paired["success_count"], 7)
            self.assertEqual(paired["failure_count"], 2)
            self.assertEqual(paired["missing_observation_count"], 1)
            self.assertEqual(paired["paired_observation_count"], 7)
            self.assertAlmostEqual(paired["mean"], 25 / 7)
        self.assertEqual(result["controls"], baseline["controls"])
        self.assertEqual(result["paired_bootstrap"], baseline["paired_bootstrap"])

    def test_native_latency_is_separated_by_entry_regime(self):
        source, r2, kai, vela, kai_native, vela_native = sample_inputs()
        pico, pico_native = pico_inputs(source)
        result = build_comparison(
            source, r2, kai, vela, kai_native, vela_native,
            pico_decisions=pico, pico_native_results=pico_native, resamples=2, seed=17,
        )
        by_entry = result["performance"]["native_e2e_by_entry"]
        self.assertEqual(by_entry["kai"]["automatic"]["sample_count"], 4)
        self.assertEqual(by_entry["kai"]["explicit"]["sample_count"], 1)
        self.assertEqual(by_entry["kai"]["overall"]["sample_count"], 5)
        self.assertEqual(by_entry["pico"]["explicit"]["task_sample_count"], 1)

    def test_duplicate_missing_unknown_and_invalid_repeat_records_are_rejected(self):
        source, r2, kai, vela, kai_native, vela_native = sample_inputs()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_comparison(source, r2, kai + [dict(kai[0])], vela, kai_native, vela_native, resamples=2)
        with self.assertRaisesRegex(ValueError, "missing repeat_index=0"):
            build_comparison(source, r2, kai[:-1], vela, kai_native, vela_native, resamples=2)
        with self.assertRaisesRegex(ValueError, "unknown case id"):
            build_comparison(source, r2, kai + [decision("unknown", "easy")], vela, kai_native, vela_native, resamples=2)
        for invalid in (-1, True, "0"):
            with self.subTest(repeat_index=invalid):
                rows = [dict(row) for row in kai]
                rows[0]["repeat_index"] = invalid
                with self.assertRaisesRegex(ValueError, "repeat_index"):
                    build_comparison(source, r2, rows, vela, kai_native, vela_native, resamples=2)
        repeated_only = [dict(row, repeat_index=1) for row in kai]
        with self.assertRaisesRegex(ValueError, "missing repeat_index=0"):
            build_comparison(source, r2, repeated_only, vela, kai_native, vela_native, resamples=2)
        mixed = kai + [{**kai[0], "control": "vela_standalone"}]
        with self.assertRaisesRegex(ValueError, "cannot mix control-tagged"):
            build_comparison(source, r2, mixed, vela, kai_native, vela_native, resamples=2)

    def test_dataset_duplicates_and_invalid_bootstrap_options_are_rejected(self):
        source, r2, kai, vela, kai_native, vela_native = sample_inputs()
        source["cases"].append(dict(source["cases"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate case id"):
            build_comparison(source, r2, kai, vela, kai_native, vela_native, resamples=2)
        for invalid in (0, -1, True, 1.5):
            with self.subTest(resamples=invalid):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    build_comparison(*sample_inputs(), resamples=invalid)

    def test_mapping_inputs_and_nested_case_ids_are_supported(self):
        source, r2, kai, vela, kai_native, vela_native = sample_inputs()
        mapping = {row["id"]: {"case": {"id": row["id"]}, **{k: v for k, v in row.items() if k != "id"}} for row in kai}
        result = build_comparison(source, r2, mapping, vela, kai_native, vela_native, resamples=2)
        self.assertEqual(result["controls"]["kai_standalone"]["preferred_accuracy"]["numerator"], 4)

    def test_optional_pico_controls_extend_every_analysis_with_canonical_mapping(self):
        source, r2, kai, vela, kai_native, vela_native = sample_inputs()
        pico, pico_native = pico_inputs(source)
        result = build_comparison(
            source, r2, kai, vela, kai_native, vela_native,
            pico_decisions=pico, pico_native_results=pico_native, resamples=10, seed=17,
        )
        expected = [
            "r2_native_rules", "kai_standalone", "kai_native_semantic_router",
            "vela_standalone", "vela_native_semantic_router", "pico_standalone",
            "pico_native_semantic_router",
        ]
        self.assertEqual(list(result["controls"]), expected)
        self.assertEqual(result["metadata"]["controls"], expected)
        self.assertEqual(result["controls"]["pico_standalone"]["preferred_accuracy"]["numerator"], 4)
        self.assertEqual(result["controls"]["pico_standalone"]["difficulty"]["accuracy"], 3 / 5)
        self.assertEqual(result["paired_bootstrap"]["kai_standalone_vs_pico_standalone"]["preferred_agreement"]["difference"], 0.0)
        self.assertIn("pico_native_semantic_router_vs_vela_native_semantic_router", result["paired_bootstrap"])
        self.assertEqual(result["route_migrations"]["pico_standalone_to_vela_standalone"]["matrix"][STEP][FLASH], 2)
        self.assertEqual(result["route_migrations"]["pico_native_to_kai_native"]["paired_case_count"], 5)
        transitions = result["transitions"]["standalone"]
        self.assertEqual([row["id"] for row in transitions["pico_correct_vela_wrong"]], ["b", "c", "d"])
        self.assertEqual([row["id"] for row in transitions["pico_wrong_vela_correct"]], ["e"])
        self.assertEqual(result["transitions"]["native_semantic_router"]["pico_wrong_vela_correct"][0]["id"], "b")
        self.assertEqual(set(result["slices"]["coding"]["controls"]), set(expected))
        self.assertEqual(result["standalone_native_route_agreement"]["pico"]["numerator"], 3)
        performance = result["performance"]
        self.assertEqual(performance["model_only_forward"]["pico"]["p95"], 2.0)
        self.assertEqual(performance["native_e2e"]["pico"]["sample_count"], 5)
        self.assertEqual(performance["paired_pico_minus_kai"]["standalone"]["mean"], -28.0)
        self.assertEqual(performance["paired_pico_minus_vela"]["native_e2e"]["paired_observation_count"], 5)
        self.assertEqual(performance["paired_native_minus_r2"]["pico"]["mean"], 1.0)
        with self.assertRaisesRegex(TypeError, "positional"):
            build_comparison(source, r2, kai, vela, pico, kai_native, vela_native, pico_native)
        with self.assertRaisesRegex(ValueError, "both pico"):
            build_comparison(source, r2, kai, vela, kai_native, vela_native, pico_decisions=pico)

    def test_three_model_consensus_reports_case_disagreements_and_correctness(self):
        source, r2, kai, vela, kai_native, vela_native = sample_inputs()
        pico, pico_native = pico_inputs(source)
        result = build_comparison(
            source, r2, kai, vela, kai_native, vela_native,
            pico_decisions=pico, pico_native_results=pico_native, resamples=5, seed=17,
        )
        consensus = result["three_model_consensus"]
        self.assertEqual(set(consensus), {"standalone", "native_semantic_router"})
        standalone = consensus["standalone"]
        self.assertEqual(standalone["summary"]["unanimous_correct_cases"], 1)
        self.assertEqual(standalone["summary"]["route_disagreement_cases"], 4)
        self.assertEqual(standalone["summary"]["correctness_disagreement_cases"], 4)
        self.assertEqual(standalone["summary"]["paired_case_count"], 5)
        self.assertEqual(standalone["cases"][4]["selected_models"]["pico"], FLASH)
        self.assertFalse(standalone["cases"][4]["unanimous_route"])
        self.assertEqual(consensus["native_semantic_router"]["cases"][1]["correct_models"], ["vela"])

    def test_safety_error_overlap_and_complementarity_analyses(self):
        source, r2, kai, vela, kai_native, vela_native = sample_inputs()
        pico, pico_native = pico_inputs(source)
        result = build_comparison(
            source, r2, kai, vela, kai_native, vela_native,
            pico_decisions=pico, pico_native_results=pico_native, resamples=5, seed=17,
        )
        strict = result["strict_unsafe_analysis"]
        self.assertEqual(strict["models"]["kai"]["case_ids"], ["e"])
        self.assertEqual(strict["models"]["vela"]["case_ids"], ["b"])
        self.assertEqual(strict["models"]["pico"]["case_ids"], ["e"])
        self.assertEqual(strict["union_case_ids"], ["b", "e"])
        preferred = result["error_set_analysis"]["preferred_mismatch"]
        self.assertEqual(preferred["totals"], {"kai": 1, "vela": 3, "pico": 1})
        self.assertEqual(preferred["all_three"], [])
        self.assertEqual(preferred["pairwise"]["kai_pico"], ["e"])
        self.assertEqual(preferred["unique"]["vela"], ["b", "c", "d"])
        unacceptable = result["error_set_analysis"]["unacceptable_route"]
        self.assertEqual(unacceptable["totals"], {"kai": 1, "vela": 2, "pico": 1})
        self.assertEqual(unacceptable["unique"]["vela"], ["b", "d"])
        self.assertEqual(result["all_flash_composition"]["case_ids"], ["a"])
        self.assertEqual(result["all_flash_composition"]["acceptable_sets"], {"step5_only": 0, "flash_only": 1, "both": 0})
        disagreement = result["disagreement_analysis"]
        self.assertEqual(disagreement["case_ids"], ["b", "c", "d", "e"])
        self.assertEqual(disagreement["by_category"], {"coding": 2, "debugging": 1, "text": 1})
        self.assertEqual(disagreement["by_language"], {"zh": 1, "en": 2, "mixed": 1})
        self.assertEqual(disagreement["by_difficulty"], {"easy": 1, "medium": 1, "hard": 2})
        hard = result["hard_analysis"]
        self.assertEqual(hard["kai"]["predicted_difficulty"], {"easy": 1, "medium": 0, "hard": 1})
        self.assertEqual(hard["vela"]["preferred_error_case_ids"], ["b"])
        self.assertEqual(hard["pico"]["unacceptable_route_case_ids"], ["e"])
        coverage = result["r2_complementarity"]
        self.assertEqual(coverage["strict_unsafe"]["kai"]["r2_step5_case_ids"], ["e"])
        self.assertEqual(coverage["strict_unsafe"]["vela"]["r2_step5_case_ids"], ["b"])
        self.assertEqual(coverage["strict_unsafe"]["pico"]["r2_step5_case_ids"], ["e"])

    def test_resource_metrics_and_pareto_do_not_fabricate_missing_values(self):
        source, r2, kai, vela, kai_native, vela_native = sample_inputs()
        pico, pico_native = pico_inputs(source)
        resources = {
            "kai_standalone": {"peak_container_memory_bytes": 100, "cold_start_ms": 4, "cpu": 0.5, "model_file_bytes": 90},
            "vela_standalone": {"peak_container_memory_bytes": 300, "cold_start_ms": 6, "cpu": 0.5, "model_file_bytes": 290},
            "pico_standalone": {"peak_container_memory_bytes": 100, "cold_start_ms": 2, "cpu": 0.5, "model_file_bytes": 90},
            "pico_native_semantic_router": {"peak_container_memory_bytes": 100, "cold_start_ms": 3, "cpu": 0.5, "model_file_bytes": 90},
        }
        result = build_comparison(
            source, r2, kai, vela, kai_native, vela_native,
            pico_decisions=pico, pico_native_results=pico_native,
            resource_metrics=resources, resamples=5, seed=17,
        )
        self.assertIsNone(result["resource_metrics"]["vela_native_semantic_router"]["peak_container_memory_bytes"])
        self.assertEqual(result["resource_metrics"]["pico_standalone"]["cold_start_ms"], 2)
        pareto = result["pareto_analysis"]
        self.assertEqual(pareto["frontier"], ["pico_standalone"])
        self.assertIn("missing_p95_model_only_forward_latency", pareto["excluded"]["r2_native_rules"])
        self.assertIn("missing_peak_container_memory_bytes", pareto["excluded"]["vela_native_semantic_router"])
        self.assertEqual(pareto["objectives"]["preferred_accuracy"]["direction"], "maximize")
        native_pareto = result["native_e2e_pareto_analysis"]
        self.assertIn("p95_native_e2e_latency", native_pareto["objectives"])
        self.assertIn("pico_native_semantic_router", native_pareto["candidates"])
        without_resources = build_comparison(
            source, r2, kai, vela, kai_native, vela_native,
            pico_decisions=pico, pico_native_results=pico_native, resamples=2, seed=17,
        )
        self.assertEqual(without_resources["pareto_analysis"]["frontier"], [])
        self.assertIn("missing_peak_container_memory_bytes", without_resources["pareto_analysis"]["excluded"]["kai_standalone"])
        with self.assertRaisesRegex(ValueError, "unknown control"):
            build_comparison(
                source, r2, kai, vela, kai_native, vela_native, pico_decisions=pico,
                pico_native_results=pico_native, resource_metrics={"unknown": {}}, resamples=2,
            )
        with self.assertRaisesRegex(ValueError, "peak_container_memory_bytes"):
            build_comparison(
                source, r2, kai, vela, kai_native, vela_native, pico_decisions=pico,
                pico_native_results=pico_native, resource_metrics={"pico_standalone": {"peak_container_memory_bytes": True}}, resamples=2,
            )

    def test_pareto_uses_clean_success_latency_and_excludes_missing_forward_metrics(self):
        source, r2, kai, vela, kai_native, vela_native = sample_inputs()
        kai.append(decision("a", "easy", 5000, repeat_index=1, status="timeout", confidence=None, server_forward_ms=None))
        for row in vela:
            row["server_forward_ms"] = None
        kai_native.append(native("a", FLASH, 5000, repeat_index=1, status="timeout"))
        resources = {
            control: {"peak_container_memory_bytes": 100}
            for control in ("kai_standalone", "vela_standalone", "kai_native_semantic_router", "vela_native_semantic_router")
        }
        result = build_comparison(
            source, r2, kai, vela, kai_native, vela_native,
            resource_metrics=resources, resamples=2, seed=17,
        )
        pareto = result["pareto_analysis"]
        self.assertEqual(pareto["candidates"]["kai_standalone"]["p95_model_only_forward_latency"], 48.0)
        self.assertNotIn("vela_standalone", pareto["candidates"])
        self.assertIn("missing_p95_model_only_forward_latency", pareto["excluded"]["vela_standalone"])
        native_pareto = result["native_e2e_pareto_analysis"]
        self.assertEqual(native_pareto["candidates"]["kai_native_semantic_router"]["p95_native_e2e_latency"], 6.8)


class VelaComparisonCliTests(unittest.TestCase):
    def write_inputs(self, folder):
        source, r2, kai, vela, kai_native, vela_native = sample_inputs()
        pico, pico_native = pico_inputs(source)
        dataset_path = folder / "cases.json"
        dataset_path.write_text(json.dumps(source), encoding="utf-8")
        paths = {}
        for name, rows in (
            ("r2", r2), ("kai", kai), ("vela", vela),
            ("kai_native", kai_native), ("vela_native", vela_native),
            ("pico", pico), ("pico_native", pico_native),
        ):
            path = folder / f"{name}.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            paths[name] = path
        return dataset_path, paths

    def cli_args(self, dataset_path, paths, output):
        return [
            "--dataset", str(dataset_path), "--r2-results", str(paths["r2"]),
            "--kai-decisions", str(paths["kai"]), "--vela-decisions", str(paths["vela"]),
            "--pico-decisions", str(paths["pico"]),
            "--kai-native-results", str(paths["kai_native"]),
            "--vela-native-results", str(paths["vela_native"]),
            "--pico-native-results", str(paths["pico_native"]),
            "--output-dir", str(output), "--resamples", "5", "--seed", "17",
        ]

    def test_cli_writes_json_csv_and_markdown_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dataset_path, paths = self.write_inputs(folder)
            metadata = folder / "vela-run.json"
            metadata.write_text(json.dumps({"run_id": "vela-test", "performance_repeats": 1}), encoding="utf-8")
            output = folder / "out"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = comparison_main([
                    *self.cli_args(dataset_path, paths, output),
                    "--run-metadata", f"vela_standalone={metadata}",
                ])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(stdout.getvalue())["status"], "completed")
            for name in ("comparison.json", "metrics.csv", "bootstrap.csv", "route_migrations.csv",
                         "transitions.csv", "performance.csv", "consensus.csv", "pareto.csv",
                         "resource_metrics.csv", "strict_unsafe.csv", "error_sets.csv",
                         "all_flash.csv", "disagreement_distribution.csv", "hard_analysis.csv",
                         "r2_complementarity.csv", "analysis.md"):
                self.assertTrue((output / name).is_file(), name)
            payload = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["provenance"]["run_metadata"]["vela_standalone"]["value"]["run_id"], "vela-test")
            with (output / "metrics.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 7)
            self.assertIn("Vela", (output / "analysis.md").read_text(encoding="utf-8"))

    def test_cli_accepts_one_control_tagged_combined_jsonl_for_all_five_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dataset_path, paths = self.write_inputs(folder)
            combined = folder / "combined.jsonl"
            rows = []
            for control, path in (
                ("r2_native_rules", paths["r2"]),
                ("kai_standalone", paths["kai"]),
                ("vela_standalone", paths["vela"]),
                ("kai_native_semantic_router", paths["kai_native"]),
                ("vela_native_semantic_router", paths["vela_native"]),
                ("pico_standalone", paths["pico"]),
                ("pico_native_semantic_router", paths["pico_native"]),
            ):
                rows.extend({**json.loads(line), "control": control} for line in path.read_text(encoding="utf-8").splitlines())
            combined.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            output = folder / "out"
            with contextlib.redirect_stdout(io.StringIO()):
                code = comparison_main([
                    "--dataset", str(dataset_path), "--r2-results", str(combined),
                    "--kai-decisions", str(combined), "--vela-decisions", str(combined),
                    "--pico-decisions", str(combined),
                    "--kai-native-results", str(combined), "--vela-native-results", str(combined),
                    "--pico-native-results", str(combined),
                    "--output-dir", str(output), "--resamples", "2",
                ])
            self.assertEqual(code, 0)
            payload = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["metadata"]["case_count"], 5)

    def test_cli_merges_standalone_latency_samples_for_performance_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dataset_path, paths = self.write_inputs(folder)
            kai_samples = folder / "kai-latency.jsonl"
            vela_samples = folder / "vela-latency.jsonl"
            pico_samples = folder / "pico-latency.jsonl"
            kai_samples.write_text(json.dumps(decision("a", "easy", 999, repeat_index=1)) + "\n", encoding="utf-8")
            vela_samples.write_text(json.dumps(decision("a", "easy", 888, repeat_index=1)) + "\n", encoding="utf-8")
            pico_samples.write_text(json.dumps(decision("a", "easy", 777, repeat_index=1)) + "\n", encoding="utf-8")
            output = folder / "out"
            with contextlib.redirect_stdout(io.StringIO()):
                code = comparison_main([
                    *self.cli_args(dataset_path, paths, output),
                    "--kai-latency-samples", str(kai_samples),
                    "--vela-latency-samples", str(vela_samples),
                    "--pico-latency-samples", str(pico_samples),
                ])
            self.assertEqual(code, 0)
            payload = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["performance"]["model_only_forward"]["kai"]["sample_count"], 6)
            self.assertEqual(payload["performance"]["model_only_forward"]["vela"]["sample_count"], 6)
            self.assertEqual(payload["performance"]["model_only_forward"]["pico"]["sample_count"], 6)
            self.assertEqual(payload["performance"]["paired_vela_minus_kai"]["standalone"]["paired_observation_count"], 6)
            self.assertEqual(payload["controls"]["kai_standalone"]["quality_case_count"], 5)

    def test_cli_performance_csv_reports_separate_observation_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dataset_path, paths = self.write_inputs(folder)
            kai = [json.loads(line) for line in paths["kai"].read_text(encoding="utf-8").splitlines()]
            kai.extend([
                decision("a", "easy", 10, repeat_index=1),
                decision("b", "hard", 5000, repeat_index=1, status="timeout", confidence=None, server_forward_ms=None),
                decision("c", "medium", 30, repeat_index=1, server_forward_ms=None),
            ])
            paths["kai"].write_text("".join(json.dumps(row) + "\n" for row in kai), encoding="utf-8")
            output = folder / "out"
            with contextlib.redirect_stdout(io.StringIO()):
                code = comparison_main(self.cli_args(dataset_path, paths, output))
            self.assertEqual(code, 0)
            with (output / "performance.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            row = next(row for row in rows if row["section"] == "model_only_forward" and row["model_or_comparison"] == "kai")
            self.assertEqual(row["success_count"], "6")
            self.assertEqual(row["failure_count"], "1")
            self.assertEqual(row["missing_observation_count"], "1")
            self.assertEqual(row["failure_latency_sample_count"], "1")
            self.assertEqual(row["failure_latency_mean"], "5000.0")

    def test_cli_latency_merge_does_not_hide_duplicate_decision_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dataset_path, paths = self.write_inputs(folder)
            original = paths["kai"].read_text(encoding="utf-8")
            paths["kai"].write_text(original + original, encoding="utf-8")
            latency = folder / "kai-latency.jsonl"
            latency.write_text(json.dumps(decision("a", "easy", 999, repeat_index=1)) + "\n", encoding="utf-8")
            output = folder / "out"
            with contextlib.redirect_stderr(io.StringIO()):
                code = comparison_main([
                    *self.cli_args(dataset_path, paths, output),
                    "--kai-latency-samples", str(latency),
                ])
            self.assertEqual(code, 2)
            self.assertFalse(output.exists())

    def test_cli_rejects_mixed_tagged_and_untagged_combined_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dataset_path, paths = self.write_inputs(folder)
            r2_rows = [json.loads(line) for line in paths["r2"].read_text(encoding="utf-8").splitlines()]
            r2_rows[0]["control"] = "r2_native_rules"
            paths["r2"].write_text("".join(json.dumps(row) + "\n" for row in r2_rows), encoding="utf-8")
            output = folder / "out"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = comparison_main(self.cli_args(dataset_path, paths, output))
            self.assertEqual(code, 2)
            self.assertIn("cannot mix control-tagged", stderr.getvalue())
            self.assertFalse(output.exists())

    def test_cli_resource_metrics_pareto_and_three_model_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dataset_path, paths = self.write_inputs(folder)
            resources = folder / "resources.json"
            resources.write_text(json.dumps({
                "pico_standalone": {"peak_container_memory_bytes": 100, "cold_start_ms": 2, "cpu": 0.5, "model_file_bytes": 90},
                "pico_native_semantic_router": {"peak_container_memory_bytes": 100, "cold_start_ms": 3, "cpu": 0.5, "model_file_bytes": 90},
                "kai_standalone": {"peak_container_memory_bytes": 200},
                "vela_standalone": {"peak_container_memory_bytes": 300},
            }), encoding="utf-8")
            output = folder / "out"
            with contextlib.redirect_stdout(io.StringIO()):
                code = comparison_main(self.cli_args(dataset_path, paths, output) + ["--resource-metrics", str(resources)])
            self.assertEqual(code, 0)
            payload = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["pareto_analysis"]["frontier"], ["pico_standalone"])
            self.assertEqual(payload["provenance"]["inputs"]["resource_metrics"]["sha256"], hashlib.sha256(resources.read_bytes()).hexdigest())
            with (output / "consensus.csv").open(encoding="utf-8", newline="") as handle:
                consensus_rows = list(csv.DictReader(handle))
            self.assertEqual({row["scope"] for row in consensus_rows}, {"standalone", "native_semantic_router"})
            with (output / "pareto.csv").open(encoding="utf-8", newline="") as handle:
                pareto_rows = list(csv.DictReader(handle))
            self.assertTrue(all(row["frontier"] == "true" for row in pareto_rows))
            with (output / "resource_metrics.csv").open(encoding="utf-8", newline="") as handle:
                resource_rows = list(csv.DictReader(handle))
            self.assertEqual(len(resource_rows), 7)
            self.assertEqual(next(row for row in resource_rows if row["control"] == "vela_native_semantic_router")["peak_container_memory_bytes"], "")
            markdown = (output / "analysis.md").read_text(encoding="utf-8")
            self.assertIn("Three-model consensus", markdown)
            self.assertIn("Pareto", markdown)
            self.assertIn("Resource metrics", markdown)
            self.assertIn("| vela_native_semantic_router |  |  |  |  |", markdown)

    def test_cli_requires_all_pico_observation_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dataset_path, paths = self.write_inputs(folder)
            args = self.cli_args(dataset_path, paths, folder / "out")
            index = args.index("--pico-native-results")
            del args[index:index + 2]
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                comparison_main(args)
            self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
