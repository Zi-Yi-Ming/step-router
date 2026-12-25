from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from scripts import bootstrap_semantic_metrics as bootstrap


def prediction(selected_model, status="ok"):
    return {"selected_model": selected_model, "status": status}


def case(case_id, family_id="f1", acceptable_models=None, difficulty="hard"):
    acceptable_models = acceptable_models or [bootstrap.STEP]
    return {
        "id": case_id,
        "family_id": family_id,
        "preferred_model": acceptable_models[0],
        "acceptable_models": acceptable_models,
        "difficulty": difficulty,
    }


class FakeRandom:
    def __init__(self, values):
        self.values = iter(values)

    def choice(self, values):
        return next(self.values)


class SemanticBootstrapTests(unittest.TestCase):
    def test_family_sampling_preserves_duplicate_cluster_draws(self):
        weights = bootstrap.sample_family_weights(["a", "b"], FakeRandom(["a", "a", "b"]), 3)
        self.assertEqual(weights, Counter({"a": 2, "b": 1}))

    def test_duplicate_cluster_draw_changes_weighted_statistic(self):
        cases = [
            {"id": "a1", "family_id": "a", "preferred_model": "step-5", "acceptable_models": ["step-5"], "difficulty": "hard"},
            {"id": "b1", "family_id": "b", "preferred_model": "step-3.7-flash", "acceptable_models": ["step-3.7-flash"], "difficulty": "easy"},
        ]
        by = {
            ("R2", "a1"): prediction("step-5"),
            ("R2", "b1"): prediction("step-5"),
        }
        ab = bootstrap.weighted_rate(cases, by, "R2", "preferred_agreement", Counter({"a": 1, "b": 1}))
        aab = bootstrap.weighted_rate(cases, by, "R2", "preferred_agreement", Counter({"a": 2, "b": 1}))
        self.assertEqual(ab, 0.5)
        self.assertEqual(aab, 2 / 3)

    def test_same_seed_reuses_identical_family_resampling_indices(self):
        families = ["a", "b", "c"]
        first = [bootstrap.sample_family_weights(families, bootstrap.random.Random(17), 3) for _ in range(4)]
        second = [bootstrap.sample_family_weights(families, bootstrap.random.Random(17), 3) for _ in range(4)]
        self.assertEqual(first, second)

    def test_wilson_interval_for_zero_successes_is_not_degenerate(self):
        low, high = bootstrap.wilson_interval(0, 22)
        self.assertAlmostEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.14865952572596125)

    def test_weighted_rates_use_strict_denominators(self):
        cases = [
            {"id": "a", "family_id": "f1", "preferred_model": "step-5", "acceptable_models": ["step-5"], "difficulty": "hard"},
            {"id": "b", "family_id": "f1", "preferred_model": "step-5", "acceptable_models": ["step-5", "step-3.7-flash"], "difficulty": "easy"},
            {"id": "c", "family_id": "f2", "preferred_model": "step-3.7-flash", "acceptable_models": ["step-3.7-flash"], "difficulty": "easy"},
        ]
        by = {
            ("R2", "a"): prediction("step-3.7-flash"),
            ("R2", "b"): prediction("step-3.7-flash"),
            ("R2", "c"): prediction("step-5"),
        }
        weights = Counter({"f1": 2, "f2": 1})
        self.assertEqual(bootstrap.weighted_rate(cases, by, "R2", "unsafe_downgrade_rate", weights), 1.0)
        self.assertEqual(bootstrap.weighted_rate(cases, by, "R2", "step5_preferred_to_flash_rate", weights), 1.0)
        self.assertEqual(bootstrap.weighted_rate(cases, by, "R2", "over_routing_rate", weights), 1.0)
        self.assertEqual(bootstrap.weighted_rate(cases, by, "R2", "easy_over_routing_rate", weights), 1.0)

    def test_bootstrap_is_paired_and_deterministic(self):
        cases = [
            {"id": "a", "family_id": "f1", "preferred_model": "step-5", "acceptable_models": ["step-5"], "difficulty": "hard"},
            {"id": "b", "family_id": "f1", "preferred_model": "step-3.7-flash", "acceptable_models": ["step-3.7-flash"], "difficulty": "easy"},
            {"id": "c", "family_id": "f2", "preferred_model": "step-5", "acceptable_models": ["step-5", "step-3.7-flash"], "difficulty": "medium"},
        ]
        by = {
            ("R2", "a"): prediction("step-5"),
            ("R2", "b"): prediction("step-5"),
            ("R2", "c"): prediction("step-5"),
            ("R3", "a"): prediction("step-3.7-flash"),
            ("R3", "b"): prediction("step-3.7-flash"),
            ("R3", "c"): prediction("step-3.7-flash"),
        }
        families = ["f1", "f2"]
        first = bootstrap.bootstrap_metric(cases, by, "R2", "R3", "unsafe_downgrade_rate", families, 100, 17)
        second = bootstrap.bootstrap_metric(cases, by, "R2", "R3", "unsafe_downgrade_rate", families, 100, 17)
        self.assertEqual(first, second)
        self.assertEqual(first["difference"], -1.0)
        self.assertEqual(first["resamples"], 100)
        self.assertEqual(first["seed"], 17)

    def test_all_unavailable_observations_have_null_statistics(self):
        cases = [case("a"), case("b", family_id="f2")]
        by = {
            ("R2", "a"): prediction(None, "unavailable"),
            ("R2", "b"): prediction(None, "unavailable"),
            ("R3", "a"): prediction(None, "unavailable"),
            ("R3", "b"): prediction(None, "unavailable"),
        }
        weights = Counter({"f1": 1, "f2": 1})
        self.assertIsNone(bootstrap.weighted_rate(cases, by, "R2", "unsafe_downgrade_rate", weights))
        self.assertEqual(bootstrap.weighted_counts(cases, by, "R2", "unsafe_downgrade_rate", weights), (0, 0))

        result = bootstrap.bootstrap_metric(
            cases, by, "R2", "R3", "unsafe_downgrade_rate", ["f1", "f2"], 4, 17,
        )
        self.assertIsNone(result["difference"])
        self.assertIsNone(result["ci95_low"])
        self.assertIsNone(result["ci95_high"])
        self.assertEqual(result["valid_resamples"], 0)
        self.assertEqual(result["skipped_zero_denominator"], 4)
        expected = {"missing": 0, "failed": 0, "unavailable": 2, "valid": 0}
        self.assertEqual(result["sample_counts"]["left"], expected)
        self.assertEqual(result["sample_counts"]["right"], expected)
        self.assertEqual(result["sample_counts"]["paired"], expected)

    def test_one_sided_timeout_does_not_create_a_zero_rate(self):
        cases = [case("a")]
        by = {
            ("R2", "a"): prediction(bootstrap.FLASH),
            ("R3", "a"): prediction(None, "timeout"),
        }
        result = bootstrap.bootstrap_metric(
            cases, by, "R2", "R3", "unsafe_downgrade_rate", ["f1"], 3, 17,
        )
        self.assertIsNone(result["difference"])
        self.assertIsNone(result["ci95_low"])
        self.assertIsNone(result["ci95_high"])
        self.assertEqual(result["valid_resamples"], 0)
        self.assertEqual(result["sample_counts"]["right"]["failed"], 1)
        self.assertEqual(result["sample_counts"]["paired"]["failed"], 1)

    def test_paired_metric_intersects_valid_cases_before_eligibility(self):
        cases = [
            case("a"),
            case("b", family_id="f2"),
            case("c", family_id="f3", acceptable_models=[bootstrap.FLASH], difficulty="easy"),
        ]
        by = {
            ("R2", "a"): prediction(bootstrap.FLASH),
            ("R2", "b"): prediction(bootstrap.STEP),
            ("R2", "c"): prediction(bootstrap.STEP),
            ("R3", "a"): prediction(None, "timeout"),
            ("R3", "b"): prediction(bootstrap.FLASH),
            ("R3", "c"): prediction(bootstrap.STEP),
        }
        result = bootstrap.bootstrap_metric(
            cases, by, "R2", "R3", "unsafe_downgrade_rate", ["f1", "f2", "f3"], 5, 17,
        )
        self.assertEqual(result["difference"], -1.0)
        self.assertEqual(result["metric_case_count"], 1)
        self.assertEqual(result["sample_counts"]["paired"]["valid"], 2)

    def test_missing_prediction_is_counted_and_not_scored(self):
        cases = [case("a")]
        by = {("R3", "a"): prediction(bootstrap.STEP)}
        try:
            rate = bootstrap.weighted_rate(
                cases, by, "R2", "unsafe_downgrade_rate", Counter({"f1": 1}),
            )
        except KeyError:
            self.fail("missing predictions must be excluded rather than raising KeyError")
        self.assertIsNone(rate)
        result = bootstrap.bootstrap_metric(
            cases, by, "R2", "R3", "unsafe_downgrade_rate", ["f1"], 2, 17,
        )
        self.assertIsNone(result["difference"])
        self.assertEqual(result["sample_counts"]["left"]["missing"], 1)

    def test_zero_valid_denominator_has_no_interval(self):
        cases = [case("a")]
        by = {
            ("R2", "a"): prediction(["step-5"]),
            ("R3", "a"): prediction(bootstrap.STEP),
        }
        weights = Counter({"f1": 1})
        self.assertIsNone(bootstrap.weighted_rate(cases, by, "R2", "unsafe_downgrade_rate", weights))
        self.assertEqual(bootstrap.weighted_counts(cases, by, "R2", "unsafe_downgrade_rate", weights), (0, 0))
        result = bootstrap.bootstrap_metric(
            cases, by, "R2", "R3", "unsafe_downgrade_rate", ["f1"], 2, 17,
        )
        self.assertIsNone(result["difference"])
        self.assertIsNone(result["ci95_low"])
        self.assertIsNone(result["ci95_high"])
        self.assertEqual(result["sample_counts"]["left"]["failed"], 1)

    def test_duplicate_strategy_case_prediction_is_rejected(self):
        dataset_case = {**case("a"), "split": "test"}
        row = {
            "strategy": "R2",
            "case": {"id": "a"},
            **prediction(bootstrap.STEP),
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_path = root / "cases.json"
            predictions_path = root / "predictions.jsonl"
            dataset_path.write_text(json.dumps({"cases": [dataset_case]}), encoding="utf-8")
            predictions_path.write_text(
                json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate"):
                bootstrap.load_inputs(dataset_path, predictions_path, "test")

    def test_resamples_must_be_a_positive_integer(self):
        cases = [case("a")]
        by = {
            ("R2", "a"): prediction(bootstrap.STEP),
            ("R3", "a"): prediction(bootstrap.FLASH),
        }
        for invalid in (0, -1, True, 1.5):
            with self.subTest(resamples=invalid):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    bootstrap.resample_family_weights(["f1"], invalid, 17)
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    bootstrap.bootstrap_metric(
                        cases, by, "R2", "R3", "unsafe_downgrade_rate", ["f1"], invalid, 17,
                        weights_sequence=[Counter({"f1": 1})],
                    )

    def test_complete_80_record_statistics_are_unchanged(self):
        dataset = json.loads(
            (bootstrap.ROOT / "tests/fixtures/semantic_routing/cases.json").read_text(encoding="utf-8")
        )
        cases = [item for item in dataset["cases"] if item["split"] == "test"]
        selections = {
            "R2": "FSSSSSSSSSSSSSFSSSSSSSSSFSSSSSSSFSSSSSSSFSSSSSFSFSSSFSSSSSSSSSFSSSSSSSSFSFSSSSSS",
            "R3": "FSFSFSFSFSFSFFFFSSFSFSFFFSSFSFSSFSFSFSSFFSFSFSFFFSFFFFFFSSFFFSSFFSFFSFFFFSSFFSFS",
            "R4": "FSFSFSFSFSFSSSFFSSFSFSFFFSSSSFSSFSFSFSSFFSFSFSFFFSFSFSFSSSFFFSSFFSFFSFFFFSSFFSSS",
        }
        by = {
            (strategy, item["id"]): prediction(
                bootstrap.FLASH if selection == "F" else bootstrap.STEP,
            )
            for strategy, bits in selections.items()
            for item, selection in zip(cases, bits)
        }
        families = sorted({item["family_id"] for item in cases})
        weights_sequence = bootstrap.resample_family_weights(families, 5000, 20261225)
        expected = {
            "R2_vs_R3_preferred_agreement": (-0.17499999999999993, -0.31250000000000006, -0.025000000000000022),
            "R2_vs_R3_acceptable_rate": (-0.1875, -0.2875, -0.08750000000000002),
            "R2_vs_R3_flash_rate": (-0.45, -0.55, -0.35),
            "R2_vs_R3_step5_rate": (0.45000000000000007, 0.35, 0.55),
            "R2_vs_R3_step5_preferred_to_flash_rate": (-0.3142857142857143, -0.5, -0.13333333333333333),
            "R2_vs_R3_unsafe_downgrade_rate": (-0.22727272727272727, -0.4211032388663967, -0.05555555555555555),
            "R2_vs_R3_over_routing_rate": (0.606060606060606, 0.4411764705882352, 0.7692307692307693),
            "R2_vs_R3_easy_over_routing_rate": (0.6153846153846153, 0.423076923076923, 0.8),
            "R2_vs_R3_both_acceptable_flash_rate": (-0.43999999999999995, -0.6153846153846154, -0.2692307692307692),
            "R2_vs_R3_both_acceptable_step5_rate": (0.43999999999999995, 0.2692307692307693, 0.6153846153846154),
            "R2_vs_R4_preferred_agreement": (-0.16249999999999998, -0.2875, -0.025000000000000022),
            "R2_vs_R4_acceptable_rate": (-0.1499999999999999, -0.23750000000000004, -0.050000000000000044),
            "R2_vs_R4_flash_rate": (-0.3625, -0.45, -0.27499999999999997),
            "R2_vs_R4_step5_rate": (0.36250000000000004, 0.2749999999999999, 0.45000000000000007),
            "R2_vs_R4_step5_preferred_to_flash_rate": (-0.22857142857142856, -0.38888888888888884, -0.07136699507389252),
            "R2_vs_R4_unsafe_downgrade_rate": (-0.18181818181818182, -0.36363636363636365, -0.041666666666666664),
            "R2_vs_R4_over_routing_rate": (0.4848484848484848, 0.3333333333333333, 0.6451612903225806),
            "R2_vs_R4_easy_over_routing_rate": (0.5384615384615384, 0.34782608695652173, 0.7307692307692307),
            "R2_vs_R4_both_acceptable_flash_rate": (-0.36, -0.5428571428571428, -0.18518518518518517),
            "R2_vs_R4_both_acceptable_step5_rate": (0.36, 0.18518518518518523, 0.5428571428571428),
            "R3_vs_R4_preferred_agreement": (0.012499999999999956, -0.03749999999999998, 0.0625),
            "R3_vs_R4_acceptable_rate": (0.03750000000000009, 0.0, 0.08749999999999991),
            "R3_vs_R4_flash_rate": (0.08750000000000002, 0.025000000000000022, 0.16249999999999998),
            "R3_vs_R4_step5_rate": (-0.08750000000000002, -0.16249999999999998, -0.025000000000000022),
            "R3_vs_R4_step5_preferred_to_flash_rate": (0.08571428571428574, 0.0, 0.17948717948717952),
            "R3_vs_R4_unsafe_downgrade_rate": (0.04545454545454544, 0.0, 0.14999999999999997),
            "R3_vs_R4_over_routing_rate": (-0.12121212121212122, -0.24324324324324326, -0.028571428571428567),
            "R3_vs_R4_easy_over_routing_rate": (-0.07692307692307693, -0.19354838709677422, 0.0),
            "R3_vs_R4_both_acceptable_flash_rate": (0.07999999999999996, 0.0, 0.20833333333333326),
            "R3_vs_R4_both_acceptable_step5_rate": (-0.07999999999999996, -0.20833333333333331, 0.0),
        }
        for left, right in (("R2", "R3"), ("R2", "R4"), ("R3", "R4")):
            for metric in bootstrap.METRICS:
                with self.subTest(pair=(left, right), metric=metric):
                    result = bootstrap.bootstrap_metric(
                        cases, by, left, right, metric, families, 5000, 20261225,
                        weights_sequence=weights_sequence,
                    )
                    key = f"{left}_vs_{right}_{metric}"
                    self.assertEqual(
                        (result["difference"], result["ci95_low"], result["ci95_high"]),
                        expected[key],
                    )


if __name__ == "__main__":
    unittest.main()
