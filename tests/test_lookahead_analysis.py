from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from step_router import cache
from step_router.experiment import FLASH, STEP
from scripts.compare_lookahead import (
    replay_run,
    run_grid,
    run_output_bias_grid,
    simulate_policy,
    summarize_grid,
    summarize_output_bias,
)
from step_router.lookahead import LookaheadConfig


def history_row(turn, **overrides):
    row = {
        "run_id": "r",
        "group": "T",
        "repeat": 0,
        "turn": turn,
        "prefix_id": "p",
        "model": "step-5",
        "model_key": "step5",
        "prompt_tokens": 1000,
        "cached_tokens": 0,
        "completion_tokens": 10,
        "estimated_input_tokens": 900 + (turn - 1) * 100,
        "estimated_input_delta_tokens": 900 if turn == 1 else 100,
        "mock": True,
        "observed": False,
        "ok": True,
    }
    row.update(overrides)
    return row


class LookaheadAnalysisTests(unittest.TestCase):
    def _write_history(self, tmp, rows, history_mode="fixed"):
        path = Path(tmp) / "turns.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        (Path(tmp) / "run.json").write_text(json.dumps({"history_mode": history_mode}), encoding="utf-8")
        return path

    def test_grid_is_simulated_and_covers_requested_dimensions(self):
        rows, comparisons = run_grid()
        summary = summarize_grid(comparisons)
        self.assertEqual(summary["data_kind"], "simulated")
        self.assertEqual(summary["scenarios"], 7500)
        self.assertEqual(len(rows), 45000)
        self.assertTrue(all(row["data_kind"] == "simulated" for row in rows))
        self.assertEqual({row["policy"] for row in rows}, {"A", "B", "E", "F", "G", "G0"})
        self.assertEqual({row["context_tokens"] for row in rows}, {2048, 8192, 16384, 32768, 65536})
        self.assertEqual({row["growth_tokens"] for row in rows}, {0, 256, 1024, 4096, 8192})
        self.assertEqual({row["return_probability"] for row in rows}, {0.0, 0.25, 0.5, 0.75, 1.0})
        self.assertEqual({row["cache_retention_probability"] for row in rows}, {0.0, 0.5, 0.9, 1.0})
        self.assertTrue(all(row["step_predicted_output_tokens"] == row["step_actual_output_tokens"] for row in rows))
        self.assertTrue(all(row["flash_predicted_output_tokens"] == row["flash_actual_output_tokens"] for row in rows))
        self.assertEqual(summary["g_vs_g0"]["cheaper"] + summary["g_vs_g0"]["equal"] + summary["g_vs_g0"]["more_expensive"], 7500)

    def test_output_bias_decouples_predicted_and_actual_outputs(self):
        config = LookaheadConfig(
            return_probability=0.0,
            cache_retention_probability=1.0,
            expected_output_tokens_by_model={STEP: 2048, FLASH: 32},
        )
        predicted = {STEP: 2048, FLASH: 32}
        actual = {STEP: 2048, FLASH: 2048}
        baseline = simulate_policy("G", 8192, 0, config, predicted)
        biased = simulate_policy("G", 8192, 0, config, predicted, actual)
        self.assertNotEqual(baseline["total_cost"], biased["total_cost"])
        rows, comparisons = run_output_bias_grid()
        summary = summarize_output_bias(comparisons)
        self.assertEqual(summary["data_kind"], "simulated")
        self.assertTrue(all(row["data_kind"] == "simulated" for row in rows))
        self.assertTrue(any(row["step_predicted_output_tokens"] != row["step_actual_output_tokens"] for row in rows))
        self.assertEqual(set(summary["by_output_prediction_bias"]), {"-0.5", "-0.25", "0.0", "0.25", "0.5", "1.0"})

    def test_replay_separates_observed_counterfactual_and_estimates(self):
        row = history_row(3, model="step-3.7-flash", model_key="step37-flash", mock=False, observed=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_history(tmp, [row])
            observed, counterfactual, replay = replay_run(path)
        self.assertEqual({item["data_kind"] for item in observed}, {"successful_observed"})
        self.assertEqual({item["data_kind"] for item in counterfactual}, {"counterfactual_estimate"})
        self.assertEqual({item["data_kind"] for item in replay}, {"counterfactual_estimate"})
        self.assertEqual({item["estimate_kind"] for item in replay}, {"policy_replay"})

    def test_counterfactual_cost_status_distinguishes_estimated_and_unavailable(self):
        rows = [
            history_row(3, run_id="valid", prompt_tokens=1000, cached_tokens=200, completion_tokens=10, mock=False, observed=True),
            history_row(3, run_id="missing", prompt_tokens=None, cached_tokens=None, completion_tokens=None, mock=False, observed=True),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_history(tmp, rows)
            _, counterfactual, _ = replay_run(path)
        by_run = {row["run_id"]: row for row in counterfactual}
        self.assertEqual(by_run["valid"]["cost_status"], "estimated")
        self.assertEqual(by_run["valid"]["cost_reason"], "fixed_32_output_counterfactual")
        self.assertEqual(by_run["missing"]["cost_status"], "unavailable")
        self.assertEqual(by_run["missing"]["cost_reason"], "missing_or_invalid_usage")

    def test_historical_replay_uses_observed_prompt_until_path_diverges(self):
        rows = [
            history_row(1, prompt_tokens=1000, estimated_input_tokens=900, mock=False, observed=True),
            history_row(2, prompt_tokens=1031, estimated_input_tokens=1031, mock=False, observed=True),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_history(tmp, rows)
            _, _, replay = replay_run(path)
        f_rows = [row for row in replay if row["policy"] == "F"]
        self.assertEqual([row["replay_model"] for row in f_rows], ["step5", "step5"])
        self.assertEqual([row["state_update_source"] for row in f_rows], ["observed", "observed"])

    def test_historical_replay_marks_estimates_after_policy_diverges(self):
        rows = [
            history_row(1, prompt_tokens=1000, estimated_input_tokens=900),
            history_row(2, prompt_tokens=2100, estimated_input_tokens=2000, estimated_input_delta_tokens=1100),
            history_row(3, model="step-3.7-flash", model_key="step37-flash", prompt_tokens=2200, estimated_input_tokens=2200),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_history(tmp, rows)
            _, _, replay = replay_run(path)
        f_rows = [row for row in replay if row["policy"] == "F"]
        self.assertEqual(f_rows[1]["replay_model"], "step37-flash")
        self.assertEqual(f_rows[1]["state_update_source"], "estimated_at_divergence")

    def test_failed_observed_usage_is_not_used_as_successful_state(self):
        rows = [
            history_row(1, prompt_tokens=1000, estimated_input_tokens=900, mock=False, observed=True),
            history_row(2, prompt_tokens=99999, estimated_input_tokens=1031, estimated_input_delta_tokens=131, mock=False, observed=True, ok=False),
            history_row(3, prompt_tokens=2200, estimated_input_tokens=1231, estimated_input_delta_tokens=200),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_history(tmp, rows)
            _, _, replay = replay_run(path)
        f_rows = [row for row in replay if row["policy"] == "F"]
        self.assertEqual(f_rows[1]["state_update_source"], "estimated_failed_observed_unused")
        self.assertEqual(f_rows[2]["prompt_estimate"], 1231)

    def test_missing_observed_usage_is_marked_as_estimate(self):
        rows = [
            history_row(1, prompt_tokens=1000, estimated_input_tokens=900, mock=False, observed=True),
            history_row(2, prompt_tokens=None, estimated_input_tokens=1031, estimated_input_delta_tokens=131, mock=False, observed=True),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_history(tmp, rows)
            _, _, replay = replay_run(path)
        f_rows = [row for row in replay if row["policy"] == "F"]
        self.assertEqual(f_rows[1]["state_update_source"], "estimated_missing_usage")

    def test_fixed_history_replay_after_divergence_uses_independent_delta(self):
        rows = [
            history_row(1, prompt_tokens=1000, estimated_input_tokens=900),
            history_row(2, prompt_tokens=2100, estimated_input_tokens=2000, estimated_input_delta_tokens=1100),
            history_row(3, prompt_tokens=9999, estimated_input_tokens=9999, estimated_input_delta_tokens=500),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_history(tmp, rows, "fixed")
            _, _, replay = replay_run(path)
        f_rows = [row for row in replay if row["policy"] == "F"]
        self.assertEqual(f_rows[1]["replay_model"], "step37-flash")
        self.assertEqual(f_rows[2]["prompt_estimate"], 2500)
        self.assertEqual(f_rows[2]["state_update_source"], "estimated_independent_increment")

    def test_model_history_replay_after_divergence_marks_unavailable(self):
        rows = [
            history_row(1, prompt_tokens=1000, estimated_input_tokens=900),
            history_row(2, prompt_tokens=2100, estimated_input_tokens=2000, estimated_input_delta_tokens=1100),
            history_row(3, prompt_tokens=9999, estimated_input_tokens=9999, estimated_input_delta_tokens=500),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_history(tmp, rows, "model")
            _, _, replay = replay_run(path)
        f_rows = [row for row in replay if row["policy"] == "F"]
        self.assertIsNone(f_rows[2]["prompt_estimate"])
        self.assertIsNone(f_rows[2]["replay_model"])
        self.assertEqual(f_rows[2]["decision_status"], "unavailable")

    def test_unselected_model_usage_does_not_change_post_divergence_replay(self):
        def run(unselected_prompt):
            rows = [
                history_row(1, prompt_tokens=1000, estimated_input_tokens=900),
                history_row(2, prompt_tokens=2100, estimated_input_tokens=2000, estimated_input_delta_tokens=1100),
                history_row(3, prompt_tokens=unselected_prompt, estimated_input_tokens=unselected_prompt, estimated_input_delta_tokens=500),
            ]
            with tempfile.TemporaryDirectory() as tmp:
                path = self._write_history(tmp, rows, "fixed")
                _, _, replay = replay_run(path)
            return [(row["turn"], row["replay_model"], row["prompt_estimate"]) for row in replay if row["policy"] == "F"]

        self.assertEqual(run(9999), run(50000))

    def test_replay_isolates_run_group_repeat_and_prefix(self):
        rows = [
            history_row(1, run_id="r1", repeat=0, prefix_id="p0"),
            history_row(1, run_id="r1", repeat=1, prefix_id="p1"),
            history_row(1, run_id="r2", repeat=0, prefix_id="p2"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_history(tmp, rows)
            _, _, replay = replay_run(path)
        f_rows = [row for row in replay if row["policy"] == "F"]
        self.assertEqual({(row["run_id"], row["repeat"]) for row in f_rows}, {("r1", 0), ("r1", 1), ("r2", 0)})
        self.assertTrue(all(row["expected_cached_estimate"] == 0 for row in f_rows))

    def test_prefix_mismatch_marks_replay_unavailable(self):
        rows = [history_row(1, prefix_id="p1"), history_row(2, prefix_id="p2")]
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_history(tmp, rows)
            _, _, replay = replay_run(path)
        self.assertTrue(all(row["decision_status"] == "unavailable" for row in replay))
        self.assertTrue(all(not row["prefix_valid"] for row in replay))

    def test_replay_handles_missing_usage_and_custom_provider_ids(self):
        rows = [
            history_row(1, model="custom-step", prompt_tokens=1000, cached_tokens=None, mock=False, observed=True),
            history_row(2, model="custom-step", prompt_tokens=None, cached_tokens=None, completion_tokens=None, mock=False, observed=True, ok=False),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_history(tmp, rows)
            observed, _, _ = replay_run(path)
        self.assertIsNone(observed[0]["total"])
        self.assertEqual(observed[0]["cost_status"], "unavailable")
        self.assertIsNone(observed[1]["total"])
        self.assertEqual(observed[1]["data_kind"], "failed_observed")

    def test_observed_mock_and_simulation_data_kinds_are_distinct(self):
        rows = [
            history_row(1, mock=False, observed=True),
            history_row(2, mock=False, observed=True, ok=False),
            history_row(3, mock=True, observed=False),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_history(tmp, rows)
            observed, _, _ = replay_run(path)
        self.assertEqual([row["data_kind"] for row in observed], ["successful_observed", "failed_observed", "mock"])
        self.assertEqual([row["eligible_for_policy_metrics"] for row in observed], [True, False, False])

    def test_historical_replay_matches_production_f_engine_before_divergence(self):
        prompts = iter((1000, 1031, 2100, 2200))
        def transport(_url, model, *_args, **_kwargs):
            prompt = next(prompts)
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
            result = cache.run_experiment({}, Path(tmp), context_tokens=100, groups="F", history_mode="fixed", mock=True, run_id="f-replay-check", transport=transport)
            path = Path(result["folder"]) / "turns.jsonl"
            engine_rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            _, _, replay = replay_run(path)
        replay_rows = [row for row in replay if row["policy"] == "F"]
        self.assertEqual(
            [row["model_key"] for row in engine_rows],
            [row["replay_model"] for row in replay_rows],
        )


if __name__ == "__main__":
    unittest.main()
