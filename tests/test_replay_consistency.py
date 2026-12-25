from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.compare_lookahead import replay_run
from step_router import cache
from step_router.experiment import FLASH, STEP, price
from step_router.lookahead import LookaheadConfig


def history_row(turn, **overrides):
    row = {
        "run_id": "r",
        "group": "T",
        "repeat": 0,
        "turn": turn,
        "prefix_id": "p",
        "model": STEP,
        "model_key": "step5",
        "prompt_tokens": 1000,
        "cached_tokens": 0,
        "completion_tokens": 10,
        "estimated_input_tokens": 900 + (turn - 1) * 100,
        "estimated_input_delta_tokens": 900 if turn == 1 else 100,
        "mock": False,
        "observed": True,
        "ok": True,
    }
    row.update(overrides)
    return row


def write_history(tmp, rows, metadata=None):
    folder = Path(tmp)
    path = folder / "turns.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (folder / "run.json").write_text(
        json.dumps({"history_mode": "fixed"} if metadata is None else metadata),
        encoding="utf-8",
    )
    return path


def replay_transport(prompts):
    values = iter(prompts)

    def transport(_url, model, *_args, **_kwargs):
        prompt = next(values)
        usage = None if prompt is None else {
            "prompt_tokens": prompt,
            "completion_tokens": 10,
            "total_tokens": prompt + 10,
            "prompt_tokens_details": {"cached_tokens": 0},
        }
        return {
            "http_status": 200,
            "response_model": model,
            "ttft_ms": 1.0,
            "total_latency_ms": 2.0,
            "finish": "stop",
            "done": True,
            "content": "ok",
            "usage": usage,
        }

    return transport


class ReplayConsistencyTests(unittest.TestCase):
    def test_missing_usage_preserves_f_prefix_state(self):
        rows = [
            history_row(1, prompt_tokens=30000, estimated_input_tokens=30000, estimated_input_delta_tokens=30000),
            history_row(2, prompt_tokens=None, estimated_input_tokens=31000, estimated_input_delta_tokens=1000),
            history_row(3, prompt_tokens=32000, estimated_input_tokens=32000, estimated_input_delta_tokens=1000),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = write_history(tmp, rows)
            _, _, replay = replay_run(path)
        f_rows = [row for row in replay if row["policy"] == "F"]
        self.assertEqual(f_rows[2]["expected_cached_estimate"], 30000)

    def test_missing_usage_preserves_g_prefix_state(self):
        metadata = {
            "history_mode": "fixed",
            "lookahead": {
                "return_probability": 1.0,
                "cache_retention_probability": 1.0,
                "lookahead_weight": 1.0,
                "expected_output_tokens_by_model": {STEP: 32, FLASH: 32},
                "minimum_switch_savings": 0.0,
            },
        }
        rows = [
            history_row(1, prompt_tokens=30000, estimated_input_tokens=30000, estimated_input_delta_tokens=30000),
            history_row(2, prompt_tokens=None, estimated_input_tokens=40000, estimated_input_delta_tokens=10000),
            history_row(3, prompt_tokens=41000, estimated_input_tokens=41000, estimated_input_delta_tokens=1000),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = write_history(tmp, rows, metadata)
            _, _, replay = replay_run(path)
        g_rows = [row for row in replay if row["policy"] == "G"]
        self.assertEqual(g_rows[2]["expected_cached_estimate"], 30000)

    def test_g_replay_uses_saved_lookahead_config(self):
        cases = [
            (10.0, 0.0, 31000, 1000),
            (0.0, 1.0, 40000, 10000),
        ]
        for lookahead_weight, minimum_switch_savings, prompt, delta in cases:
            with self.subTest(weight=lookahead_weight, threshold=minimum_switch_savings):
                metadata = {
                    "history_mode": "fixed",
                    "lookahead": {
                        "return_probability": 1.0,
                        "cache_retention_probability": 1.0,
                        "lookahead_weight": lookahead_weight,
                        "expected_output_tokens_by_model": {STEP: 32, FLASH: 32},
                        "minimum_switch_savings": minimum_switch_savings,
                    },
                }
                rows = [
                    history_row(1, prompt_tokens=30000, estimated_input_tokens=30000, estimated_input_delta_tokens=30000),
                    history_row(2, prompt_tokens=prompt, estimated_input_tokens=prompt, estimated_input_delta_tokens=delta),
                ]
                with tempfile.TemporaryDirectory() as tmp:
                    path = write_history(tmp, rows, metadata)
                    _, _, replay = replay_run(path)
                g_rows = [row for row in replay if row["policy"] == "G"]
                self.assertEqual(g_rows[1]["replay_model"], "step5")
                self.assertEqual(g_rows[1]["expected_cached_estimate"], 30000)

    def test_missing_history_mode_does_not_assume_fixed_after_divergence(self):
        rows = [
            history_row(1, prompt_tokens=1000, estimated_input_tokens=900),
            history_row(2, prompt_tokens=2100, estimated_input_tokens=2000, estimated_input_delta_tokens=1100),
            history_row(3, prompt_tokens=9999, estimated_input_tokens=9999, estimated_input_delta_tokens=500),
        ]
        for metadata in ({}, {"history_mode": []}, {"history_mode": {}}, {"history_mode": "unknown"}):
            with self.subTest(metadata=metadata):
                with tempfile.TemporaryDirectory() as tmp:
                    path = write_history(tmp, rows, metadata)
                    _, _, replay = replay_run(path)
                f_rows = [row for row in replay if row["policy"] == "F"]
                self.assertIsNone(f_rows[2]["history_mode"])
                self.assertIsNone(f_rows[2]["prompt_estimate"])
                self.assertEqual(f_rows[2]["prompt_estimate_source"], "unavailable_after_divergence")

    def test_history_mode_metadata_does_not_leak_across_run_ids(self):
        rows = []
        for run_id in ("r1", "r2"):
            rows.extend([
                history_row(1, run_id=run_id, prefix_id=f"{run_id}-p", prompt_tokens=1000, estimated_input_tokens=900),
                history_row(2, run_id=run_id, prefix_id=f"{run_id}-p", prompt_tokens=2100, estimated_input_tokens=2000, estimated_input_delta_tokens=1100),
                history_row(3, run_id=run_id, prefix_id=f"{run_id}-p", prompt_tokens=9999, estimated_input_tokens=9999, estimated_input_delta_tokens=500),
            ])
        cases = [
            ({"run_id": "r1", "history_mode": "fixed"}, {"r1": "fixed", "r2": None}),
            ({"history_mode": "fixed"}, {"r1": None, "r2": None}),
            ({"run_id": "other", "history_mode": "fixed"}, {"r1": None, "r2": None}),
        ]
        for metadata, expected_modes in cases:
            with self.subTest(metadata=metadata):
                with tempfile.TemporaryDirectory() as tmp:
                    path = write_history(tmp, rows, metadata)
                    _, _, replay = replay_run(path)
                f_rows = [row for row in replay if row["policy"] == "F" and row["turn"] == 3]
                by_run = {row["run_id"]: row for row in f_rows}
                self.assertEqual({run_id: row["history_mode"] for run_id, row in by_run.items()}, expected_modes)
                self.assertEqual(by_run["r1"]["prompt_estimate"], 2500 if expected_modes["r1"] == "fixed" else None)
                self.assertEqual(by_run["r2"]["prompt_estimate"], 2500 if expected_modes["r2"] == "fixed" else None)

    def test_g_config_metadata_does_not_leak_across_run_ids(self):
        rows = []
        for run_id in ("r1", "r2"):
            rows.extend([
                history_row(1, run_id=run_id, prefix_id=f"{run_id}-p", prompt_tokens=30000, estimated_input_tokens=30000, estimated_input_delta_tokens=30000),
                history_row(2, run_id=run_id, prefix_id=f"{run_id}-p", prompt_tokens=31000, estimated_input_tokens=31000, estimated_input_delta_tokens=1000),
            ])
        recorded = {
            "run_id": "r1",
            "history_mode": "fixed",
            "lookahead": {
                "return_probability": 1.0,
                "cache_retention_probability": 1.0,
                "lookahead_weight": 10.0,
                "expected_output_tokens_by_model": {STEP: 32, FLASH: 32},
                "minimum_switch_savings": 0.0,
            },
        }
        cases = [
            (recorded, {"r1": "recorded", "r2": "default"}),
            ({"history_mode": "fixed", "lookahead": recorded["lookahead"]}, {"r1": "default", "r2": "default"}),
            ({"run_id": "other", "history_mode": "fixed", "lookahead": recorded["lookahead"]}, {"r1": "default", "r2": "default"}),
        ]
        for metadata, expected_sources in cases:
            with self.subTest(metadata=metadata):
                with tempfile.TemporaryDirectory() as tmp:
                    path = write_history(tmp, rows, metadata)
                    _, _, replay = replay_run(path)
                g_rows = [row for row in replay if row["policy"] == "G" and row["turn"] == 2]
                by_run = {row["run_id"]: row for row in g_rows}
                self.assertEqual(
                    {run_id: row.get("lookahead_config_source") for run_id, row in by_run.items()},
                    expected_sources,
                )
                self.assertEqual(by_run["r1"]["replay_model"], "step5" if expected_sources["r1"] == "recorded" else "step37-flash")
                self.assertEqual(by_run["r2"]["replay_model"], "step5" if expected_sources["r2"] == "recorded" else "step37-flash")

    def test_prefix_validation_rejects_missing_invalid_or_mismatched_ids(self):
        missing_prefix = history_row(2)
        missing_prefix.pop("prefix_id")
        cases = [
            [history_row(1, prefix_id="p"), history_row(2, prefix_id=None)],
            [history_row(1, prefix_id="p"), missing_prefix],
            [history_row(1, prefix_id=""), history_row(2, prefix_id="")],
            [history_row(1, prefix_id=123), history_row(2, prefix_id=123)],
            [history_row(1, prefix_id="p1"), history_row(2, prefix_id="p2")],
        ]
        for rows in cases:
            with self.subTest(prefixes=[row.get("prefix_id") for row in rows]):
                with tempfile.TemporaryDirectory() as tmp:
                    path = write_history(tmp, rows)
                    _, _, replay = replay_run(path)
                self.assertTrue(all(not row["prefix_valid"] for row in replay))
                self.assertTrue(all(row["decision_status"] == "unavailable" for row in replay))

    def test_policy_cost_is_distinct_from_fixed_32_token_control(self):
        metadata = {
            "history_mode": "fixed",
            "lookahead": {
                "return_probability": 0.5,
                "cache_retention_probability": 0.9,
                "lookahead_weight": 1.0,
                "expected_output_tokens_by_model": {STEP: 2048, FLASH: 32},
                "minimum_switch_savings": 0.0,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = write_history(tmp, [history_row(1, estimated_input_tokens=900)], metadata)
            _, _, replay = replay_run(path)
        g_row = next(row for row in replay if row["policy"] == "G")
        f_row = next(row for row in replay if row["policy"] == "F")
        self.assertEqual(g_row.get("policy_expected_output_tokens"), 2048)
        self.assertAlmostEqual(g_row.get("estimated_policy_cost"), price(STEP, 900, 0, 2048))
        self.assertEqual(g_row.get("fixed_control_output_tokens"), 32)
        self.assertAlmostEqual(g_row["estimated_cost_32_output"], price(STEP, 900, 0, 32))
        self.assertNotEqual(g_row["estimated_policy_cost"], g_row["estimated_cost_32_output"])
        self.assertEqual(f_row["policy_expected_output_tokens"], 32)
        self.assertEqual(f_row["estimated_policy_cost"], f_row["estimated_cost_32_output"])

    def test_production_f_engine_matches_replay_with_missing_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = cache.run_experiment(
                {}, Path(tmp), context_tokens=40000, groups="F", history_mode="fixed",
                mock=True, run_id="f-missing-usage", transport=replay_transport((30000, None, 32000, 33000)),
            )
            path = Path(result["folder"]) / "turns.jsonl"
            engine_rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            _, _, replay = replay_run(path)
        replay_rows = [row for row in replay if row["policy"] == "F"]
        self.assertEqual(
            [row["model_key"] for row in engine_rows],
            [row["replay_model"] for row in replay_rows],
        )
        self.assertEqual(
            [row["estimated_cached_tokens"] for row in engine_rows],
            [row["expected_cached_estimate"] for row in replay_rows],
        )

    def test_production_g_engine_matches_replay_with_saved_config_and_missing_usage(self):
        config = LookaheadConfig(
            return_probability=1.0,
            cache_retention_probability=1.0,
            expected_output_tokens_by_model={STEP: 32, FLASH: 2048},
        )
        with tempfile.TemporaryDirectory() as tmp:
            result = cache.run_experiment(
                {}, Path(tmp), context_tokens=40000, groups="G", history_mode="fixed",
                mock=True, run_id="g-missing-usage", lookahead_config=config,
                transport=replay_transport((30000, None, 32000, 33000)),
            )
            path = Path(result["folder"]) / "turns.jsonl"
            engine_rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            _, _, replay = replay_run(path)
        replay_rows = [row for row in replay if row["policy"] == "G"]
        self.assertEqual(
            [row["model_key"] for row in engine_rows],
            [row["replay_model"] for row in replay_rows],
        )
        self.assertEqual(
            [row["estimated_cached_tokens"] for row in engine_rows],
            [row["expected_cached_estimate"] for row in replay_rows],
        )


if __name__ == "__main__":
    unittest.main()
