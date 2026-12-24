from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from step_router.cache import (
    EXTRACTION_TASKS,
    FIXED_ASSISTANT,
    build_plan,
    run_experiment,
    summarize_records,
)


def transport_result(_url, model, *_args, **_kwargs):
    return {
        "http_status": 200,
        "response_model": model,
        "request_id": "controlled-mock",
        "ttft_ms": 5.0,
        "first_reasoning_ms": None,
        "first_delta_ms": 5.0,
        "time_to_headers_ms": 1.0,
        "total_latency_ms": 8.0,
        "finish": "stop",
        "done": True,
        "content": "mock response",
        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110, "prompt_tokens_details": {"cached_tokens": 0}},
    }


class ControlledCacheTests(unittest.TestCase):
    def test_group_selection_limits_plan(self):
        plan = build_plan(8192, 1, "groups", groups="A,C")
        self.assertEqual(len(plan), 8)
        self.assertEqual([item["group"] for item in plan], ["A"] * 4 + ["C"] * 4)

    def test_duplicate_groups_are_collapsed(self):
        plan = build_plan(8192, 1, "groups", groups="A,C,A")
        self.assertEqual([item["group"] for item in plan], ["A"] * 4 + ["C"] * 4)

    def test_fixed_history_uses_fixed_assistant_messages(self):
        captured = []
        def transport(_url, model, messages, *_args, **_kwargs):
            captured.append(copy.deepcopy(messages))
            return transport_result(None, model)
        with tempfile.TemporaryDirectory() as tmp:
            run_experiment({}, Path(tmp), context_tokens=100, groups="A", history_mode="fixed", mock=True, run_id="fixed", transport=transport)
        self.assertEqual(captured[1][2]["content"], FIXED_ASSISTANT[0])
        self.assertNotIn("mock response", json.dumps(captured[1]))

    def test_tool_output_is_inserted_at_selected_turn_and_retained(self):
        captured = []
        def transport(_url, model, messages, *_args, **_kwargs):
            captured.append(copy.deepcopy(messages))
            return transport_result(None, model)
        with tempfile.TemporaryDirectory() as tmp:
            run_experiment({}, Path(tmp), context_tokens=100, groups="A", tool_output_turns=[3], mock=True, run_id="tool", transport=transport)
        self.assertFalse(any("SIMULATED_TOOL_OUTPUT_BEGIN" in m["content"] for m in captured[0]))
        self.assertFalse(any("SIMULATED_TOOL_OUTPUT_BEGIN" in m["content"] for m in captured[1]))
        self.assertTrue(any("SIMULATED_TOOL_OUTPUT_BEGIN" in m["content"] for m in captured[2]))
        self.assertTrue(any("SIMULATED_TOOL_OUTPUT_BEGIN" in m["content"] for m in captured[3]))

    def test_information_extraction_task_mode(self):
        captured = []
        def transport(_url, model, messages, *_args, **_kwargs):
            captured.append(copy.deepcopy(messages))
            return transport_result(None, model)
        with tempfile.TemporaryDirectory() as tmp:
            run_experiment({}, Path(tmp), context_tokens=100, groups="A", task_mode="information-extraction", mock=True, run_id="extract", transport=transport)
        self.assertIn(EXTRACTION_TASKS[0], captured[0][1]["content"])

    def test_reasoning_effort_is_omitted_by_default_and_forwarded_when_set(self):
        seen = []
        def transport(_url, model, _messages, *_args, **kwargs):
            seen.append(kwargs)
            return transport_result(None, model)
        with tempfile.TemporaryDirectory() as tmp:
            run_experiment({}, Path(tmp), context_tokens=100, groups="A", mock=True, run_id="default-effort", transport=transport)
            run_experiment({}, Path(tmp), context_tokens=100, groups="A", mock=True, run_id="high-effort", transport=transport, reasoning_effort="high")
        self.assertTrue(all("reasoning_effort" not in call for call in seen[:4]))
        self.assertTrue(all(call.get("reasoning_effort") == "high" for call in seen[4:]))

    def test_status_flags_and_stream_fields_are_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment({}, Path(tmp), context_tokens=100, groups="A", mock=True, run_id="flags", transport=transport_result)
            rows = [json.loads(line) for line in (Path(result["folder"]) / "turns.jsonl").read_text(encoding="utf-8").splitlines()]
        row = rows[0]
        self.assertTrue(row["transport_success"])
        self.assertTrue(row["identity_verified"])
        self.assertTrue(row["generation_complete"])
        self.assertTrue(row["cache_observable"])
        self.assertEqual(row["finish_reason"], "stop")
        self.assertTrue(row["done"])
        self.assertEqual(row["first_delta_ms"], 5.0)
        self.assertEqual(row["time_to_headers_ms"], 1.0)

    def test_model_cache_statistics_are_separate(self):
        rows = [
            {"ok": True, "identity_status": "verified", "model_key": "step5", "cache_observable": True, "usage_metrics": {"prompt_tokens": 100, "cached_tokens": 0}},
            {"ok": True, "identity_status": "verified", "model_key": "step5", "cache_observable": True, "usage_metrics": {"prompt_tokens": 200, "cached_tokens": 100}},
            {"ok": True, "identity_status": "verified", "model_key": "step37-flash", "cache_observable": True, "usage_metrics": {"prompt_tokens": 300, "cached_tokens": 50}},
        ]
        summary = summarize_records(rows, planned=3)
        step5 = summary["model_cache_stats"]["step5"]
        flash = summary["model_cache_stats"]["step37-flash"]
        self.assertEqual(step5["nonzero_hit_probability"], 0.5)
        self.assertEqual(step5["conditional_cached_tokens_mean"], 100)
        self.assertAlmostEqual(step5["unconditional_weighted_hit_rate"], 100 / 300)
        self.assertEqual(flash["nonzero_hit_probability"], 1.0)
        self.assertAlmostEqual(flash["unconditional_weighted_hit_rate"], 50 / 300)


if __name__ == "__main__":
    unittest.main()
