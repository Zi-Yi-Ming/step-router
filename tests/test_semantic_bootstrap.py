from __future__ import annotations

import unittest
from collections import Counter

from scripts import bootstrap_semantic_metrics as bootstrap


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
            ("R2", "a1"): {"selected_model": "step-5"},
            ("R2", "b1"): {"selected_model": "step-5"},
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
            ("R2", "a"): {"selected_model": "step-3.7-flash"},
            ("R2", "b"): {"selected_model": "step-3.7-flash"},
            ("R2", "c"): {"selected_model": "step-5"},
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
            ("R2", "a"): {"selected_model": "step-5"},
            ("R2", "b"): {"selected_model": "step-5"},
            ("R2", "c"): {"selected_model": "step-5"},
            ("R3", "a"): {"selected_model": "step-3.7-flash"},
            ("R3", "b"): {"selected_model": "step-3.7-flash"},
            ("R3", "c"): {"selected_model": "step-3.7-flash"},
        }
        families = ["f1", "f2"]
        first = bootstrap.bootstrap_metric(cases, by, "R2", "R3", "unsafe_downgrade_rate", families, 100, 17)
        second = bootstrap.bootstrap_metric(cases, by, "R2", "R3", "unsafe_downgrade_rate", families, 100, 17)
        self.assertEqual(first, second)
        self.assertEqual(first["difference"], -1.0)
        self.assertEqual(first["resamples"], 100)
        self.assertEqual(first["seed"], 17)


if __name__ == "__main__":
    unittest.main()
