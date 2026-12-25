from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from step_router import cache
from scripts.compare_lookahead import replay_run, run_grid, summarize_grid


class LookaheadAnalysisTests(unittest.TestCase):
    def test_grid_is_labeled_simulated_and_covers_requested_dimensions(self):
        rows, comparisons = run_grid()
        summary = summarize_grid(comparisons)
        self.assertEqual(summary["data_kind"], "simulated")
        self.assertEqual(summary["scenarios"], 7500)
        self.assertEqual(len(rows), 37500)
        self.assertEqual({row["context_tokens"] for row in rows}, {2048, 8192, 16384, 32768, 65536})
        self.assertEqual({row["growth_tokens"] for row in rows}, {0, 256, 1024, 4096, 8192})
        self.assertEqual({row["return_probability"] for row in rows}, {0.0, 0.25, 0.5, 0.75, 1.0})
        self.assertEqual({row["cache_retention_probability"] for row in rows}, {0.0, 0.5, 0.9, 1.0})

    def test_replay_separates_observed_counterfactual_and_estimates(self):
        row = {
            "group": "C",
            "turn": 3,
            "model": "step-3.7-flash",
            "model_key": "step37-flash",
            "prompt_tokens": 1000,
            "cached_tokens": 0,
            "completion_tokens": 10,
            "estimated_input_tokens": 990,
            "mock": False,
            "observed": True,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "turns.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            observed, counterfactual, replay = replay_run(path)
        self.assertEqual({item["data_kind"] for item in observed}, {"historical_observed"})
        self.assertEqual({item["data_kind"] for item in counterfactual}, {"historical_counterfactual_output_32"})
        self.assertEqual({item["data_kind"] for item in replay}, {"historical_policy_replay_estimate"})
        self.assertEqual({item["policy"] for item in replay}, {"F", "G"})

    def test_historical_replay_uses_observed_prompt_until_path_diverges(self):
        rows = [
            {"group": "T", "turn": 1, "model": "step-5", "model_key": "step5", "prompt_tokens": 1000, "cached_tokens": 0, "completion_tokens": 10, "estimated_input_tokens": 900, "mock": True, "observed": False},
            {"group": "T", "turn": 2, "model": "step-5", "model_key": "step5", "prompt_tokens": 1031, "cached_tokens": 0, "completion_tokens": 10, "estimated_input_tokens": 1031, "mock": True, "observed": False},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "turns.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            _, _, replay = replay_run(path)
        f_rows = [row for row in replay if row["policy"] == "F"]
        self.assertEqual([row["replay_model"] for row in f_rows], ["step5", "step5"])
        self.assertEqual([row["state_update_source"] for row in f_rows], ["observed", "observed"])

    def test_historical_replay_marks_estimates_after_policy_diverges(self):
        rows = [
            {"group": "T", "turn": 1, "model": "step-5", "model_key": "step5", "prompt_tokens": 1000, "cached_tokens": 0, "completion_tokens": 10, "estimated_input_tokens": 900, "mock": True, "observed": False},
            {"group": "T", "turn": 2, "model": "step-5", "model_key": "step5", "prompt_tokens": 2100, "cached_tokens": 0, "completion_tokens": 10, "estimated_input_tokens": 2000, "mock": True, "observed": False},
            {"group": "T", "turn": 3, "model": "step-3.7-flash", "model_key": "step37-flash", "prompt_tokens": 2200, "cached_tokens": 0, "completion_tokens": 10, "estimated_input_tokens": 2200, "mock": True, "observed": False},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "turns.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            _, _, replay = replay_run(path)
        f_rows = [row for row in replay if row["policy"] == "F"]
        self.assertEqual(f_rows[1]["replay_model"], "step37-flash")
        self.assertEqual(f_rows[1]["state_update_source"], "estimated")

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
