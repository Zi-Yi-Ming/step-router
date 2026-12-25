from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from step_router import cache
from step_router.experiment import FLASH, STEP, choose, cost_components, price
from step_router.lookahead import LookaheadConfig, LookaheadState


class LookaheadPolicyTests(unittest.TestCase):
    def test_zero_future_cost_matches_existing_f_policy(self):
        config = LookaheadConfig(
            return_probability=0.5,
            cache_retention_probability=1.0,
            lookahead_weight=0.0,
            expected_output_tokens_by_model={STEP: 32, FLASH: 32},
            minimum_switch_savings=0.0,
        )
        state = LookaheadState(config)
        seen = {}
        previous = None
        prompts = [8257, 9237, 10302, 10343]
        for index, prompt in enumerate(prompts):
            expected = choose("F", index, prompt, seen)
            actual, _ = state.decide((0.90, 0.25, 0.22, 0.85)[index], prompt, previous)
            self.assertEqual(actual.model, expected.model)
            seen[expected.model] = prompt
            state.observe(actual.model, prompt)
            previous = actual.model

    def test_high_growth_uses_future_cache_penalty(self):
        state = LookaheadState(LookaheadConfig(
            return_probability=1.0,
            cache_retention_probability=1.0,
            lookahead_weight=1.0,
        ))
        state.observe(STEP, 9237)
        decision, details = state.decide(0.22, 10302, STEP)
        self.assertEqual(decision.model, STEP)
        self.assertEqual(details["context_growth_since_last_use"][STEP], 1065)
        self.assertGreater(details["immediate_savings"], 0)
        self.assertGreater(details["future_cache_penalty"], details["immediate_savings"])
        self.assertLess(details["net_savings"], 0)

    def test_low_return_probability_allows_switch(self):
        state = LookaheadState(LookaheadConfig(
            return_probability=0.0,
            cache_retention_probability=1.0,
            lookahead_weight=1.0,
        ))
        state.observe(STEP, 9237)
        decision, details = state.decide(0.22, 10302, STEP)
        self.assertEqual(decision.model, FLASH)
        self.assertGreater(details["future_cache_penalty"], 0.0)
        self.assertEqual(details["net_savings"], details["immediate_savings"])
        self.assertGreater(details["net_savings"], 0)

    def test_cache_invalidation_removes_expected_prefix_and_penalty(self):
        state = LookaheadState(LookaheadConfig(
            return_probability=1.0,
            cache_retention_probability=0.0,
            lookahead_weight=1.0,
        ))
        state.observe(STEP, 9237)
        decision, details = state.decide(0.22, 10302, STEP)
        self.assertEqual(decision.model, FLASH)
        self.assertEqual(details["expected_cached_tokens"][STEP], 0.0)
        self.assertEqual(details["future_cache_penalty"], 0.0)

    def test_expected_output_lengths_change_choice(self):
        def run(step_output, flash_output):
            state = LookaheadState(LookaheadConfig(
                return_probability=0.0,
                cache_retention_probability=1.0,
                expected_output_tokens_by_model={STEP: step_output, FLASH: flash_output},
            ))
            state.observe(STEP, 30000)
            return state.decide(0.2, 31000, STEP)[0].model

        self.assertEqual(run(2048, 32), FLASH)
        self.assertEqual(run(32, 2048), STEP)

    def test_missing_usage_does_not_invent_observed_prefix(self):
        state = LookaheadState(LookaheadConfig())
        state.observe(STEP, None)
        decision, details = state.decide(0.2, 8192, None)
        self.assertIn(decision.model, {STEP, FLASH})
        self.assertEqual(details["expected_cached_tokens"][STEP], 0.0)
        self.assertEqual(details["context_growth_since_last_use"][STEP], 0)

    def test_high_complexity_keeps_step5_capability_floor(self):
        state = LookaheadState(LookaheadConfig(return_probability=0.0))
        state.observe(FLASH, 100000)
        decision, details = state.decide(0.9, 100000, FLASH)
        self.assertEqual(decision.model, STEP)
        self.assertEqual(details["reason"], "complexity")

    def test_price_components_use_cny_per_million_units(self):
        components = cost_components(STEP, 1000, 800, 10)
        self.assertAlmostEqual(components["cached_input"], 0.00056)
        self.assertAlmostEqual(components["uncached_input"], 0.0014)
        self.assertAlmostEqual(components["output"], 0.0002)
        self.assertAlmostEqual(components["total"], 0.00216)
        self.assertAlmostEqual(components["total"], price(STEP, 1000, 800, 10))

    def test_minimum_switch_savings_is_in_cny(self):
        state = LookaheadState(LookaheadConfig(
            return_probability=0.0,
            cache_retention_probability=1.0,
            minimum_switch_savings=0.001,
        ))
        state.observe(STEP, 9237)
        decision, details = state.decide(0.22, 10302, STEP)
        self.assertEqual(decision.model, STEP)
        self.assertGreater(details["net_savings"], 0)
        self.assertLess(details["net_savings"], 0.001)

    def test_invalid_configuration_is_rejected(self):
        for kwargs in (
            {"return_probability": -0.1},
            {"cache_retention_probability": 1.1},
            {"lookahead_weight": -1},
            {"minimum_switch_savings": -0.1},
            {"return_probability": math.nan},
            {"cache_retention_probability": math.inf},
            {"lookahead_weight": math.nan},
            {"lookahead_weight": math.inf},
            {"minimum_switch_savings": math.nan},
            {"minimum_switch_savings": -math.inf},
            {"expected_output_tokens_by_model": {STEP: -1, FLASH: 32}},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LookaheadConfig(**kwargs)


class LookaheadCacheIntegrationTests(unittest.TestCase):
    def test_g_group_is_explicit_and_defaults_stay_a_to_f(self):
        plan = cache.build_plan(8192, 1, "lookahead", groups="G")
        self.assertEqual([item["group"] for item in plan], ["G"] * 4)
        self.assertTrue(all(item["model"] == "dynamic" for item in plan))
        default = cache.build_plan(8192, 1, "lookahead", policies=True)
        self.assertEqual(len(default), 24)
        self.assertNotIn("G", [item["group"] for item in default])

    def test_mock_g_run_persists_lookahead_details_and_config(self):
        def transport(_url, model, *_args, **_kwargs):
            return {
                "http_status": 200,
                "response_model": model,
                "ttft_ms": 1.0,
                "total_latency_ms": 2.0,
                "finish": "stop",
                "done": True,
                "content": "ok",
                "usage": {"prompt_tokens": 1000, "completion_tokens": 10, "total_tokens": 1010, "prompt_tokens_details": {"cached_tokens": 0}},
            }
        config = LookaheadConfig(return_probability=0.25, cache_retention_probability=0.5)
        with tempfile.TemporaryDirectory() as tmp:
            result = cache.run_experiment({}, Path(tmp), context_tokens=100, groups="G", mock=True, run_id="g-mock", transport=transport, lookahead_config=config)
            folder = Path(result["folder"])
            rows = [json.loads(line) for line in (folder / "turns.jsonl").read_text(encoding="utf-8").splitlines()]
            metadata = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(result["status"], "completed_mock")
        self.assertTrue(all(row["lookahead"] for row in rows))
        self.assertEqual(metadata["lookahead"]["return_probability"], 0.25)
        self.assertEqual(metadata["lookahead"]["cache_retention_probability"], 0.5)

    def test_cli_dry_run_records_g_configuration(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            cache.main([
                "--dry-run", "--groups", "G", "--return-probability", "0.25",
                "--cache-retention-probability", "0.5", "--lookahead-weight", "2",
                "--expected-output-step5", "64", "--expected-output-flash", "16",
                "--minimum-switch-savings", "0.001",
            ])
        result = json.loads(stdout.getvalue())
        self.assertEqual(result["config"]["lookahead"], {
            "return_probability": 0.25,
            "cache_retention_probability": 0.5,
            "lookahead_weight": 2.0,
            "expected_output_tokens_by_model": {STEP: 64, FLASH: 16},
            "minimum_switch_savings": 0.001,
        })

    def test_mock_g_run_tolerates_missing_usage(self):
        def transport(_url, model, *_args, **_kwargs):
            return {
                "http_status": 200,
                "response_model": model,
                "ttft_ms": 1.0,
                "total_latency_ms": 2.0,
                "finish": "stop",
                "done": True,
                "content": "ok",
                "usage": None,
            }
        with tempfile.TemporaryDirectory() as tmp:
            result = cache.run_experiment({}, Path(tmp), context_tokens=100, groups="G", mock=True, run_id="g-missing-usage", transport=transport)
            rows = [json.loads(line) for line in (Path(result["folder"]) / "turns.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(result["status"], "completed_mock")
        self.assertTrue(all(row["lookahead"]["expected_cached_tokens"][STEP] == 0 for row in rows))

    def test_future_usage_does_not_change_earlier_g_decisions(self):
        def run(future_prompt):
            calls = []
            def transport(_url, model, *_args, **_kwargs):
                calls.append(model)
                prompt = future_prompt if len(calls) >= 3 else 1000
                return {
                    "http_status": 200,
                    "response_model": model,
                    "ttft_ms": 1.0,
                    "total_latency_ms": 2.0,
                    "finish": "stop",
                    "done": True,
                    "content": "ok",
                    "usage": {"prompt_tokens": prompt, "completion_tokens": 10, "total_tokens": prompt + 10, "prompt_tokens_details": {"cached_tokens": 0}},
                }
            with tempfile.TemporaryDirectory() as tmp:
                result = cache.run_experiment({}, Path(tmp), context_tokens=100, groups="G", mock=True, run_id="g-future", transport=transport)
                rows = [json.loads(line) for line in (Path(result["folder"]) / "turns.jsonl").read_text(encoding="utf-8").splitlines()]
            return [row["model_key"] for row in rows[:2]]

        self.assertEqual(run(1000), run(100000))

    def test_mixed_group_permutations_initialize_g_state_per_group(self):
        def transport(_url, model, *_args, **_kwargs):
            return {
                "http_status": 200,
                "response_model": model,
                "ttft_ms": 1.0,
                "total_latency_ms": 2.0,
                "finish": "stop",
                "done": True,
                "content": "ok",
                "usage": {"prompt_tokens": 1000, "completion_tokens": 10, "total_tokens": 1010, "prompt_tokens_details": {"cached_tokens": 0}},
            }
        for groups in ("F,G", "G,F", "A,B,E,F,G", "G,A,F", "F,G,A"):
            with self.subTest(groups=groups), tempfile.TemporaryDirectory() as tmp:
                result = cache.run_experiment({}, Path(tmp), context_tokens=100, groups=groups, mock=True, run_id="mixed-" + groups.replace(",", "-"), transport=transport)
                rows = [json.loads(line) for line in (Path(result["folder"]) / "turns.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(result["status"], "completed_mock")
            self.assertTrue(all(row["lookahead"] for row in rows if row["group"] == "G"))

    def test_repeats_have_independent_g_state(self):
        def transport(_url, model, *_args, **_kwargs):
            return {
                "http_status": 200,
                "response_model": model,
                "ttft_ms": 1.0,
                "total_latency_ms": 2.0,
                "finish": "stop",
                "done": True,
                "content": "ok",
                "usage": {"prompt_tokens": 1000, "completion_tokens": 10, "total_tokens": 1010, "prompt_tokens_details": {"cached_tokens": 0}},
            }
        with tempfile.TemporaryDirectory() as tmp:
            result = cache.run_experiment({}, Path(tmp), context_tokens=100, groups="G", repeats=2, mock=True, run_id="g-repeats", transport=transport)
            rows = [json.loads(line) for line in (Path(result["folder"]) / "turns.jsonl").read_text(encoding="utf-8").splitlines()]
        first_turns = [row for row in rows if row["turn"] == 1]
        self.assertEqual(len(first_turns), 2)
        self.assertTrue(all(row["lookahead"]["expected_cached_tokens"][STEP] == 0 for row in first_turns))
        self.assertTrue(all(row["lookahead"]["expected_cached_tokens"][FLASH] == 0 for row in first_turns))


if __name__ == "__main__":
    unittest.main()
