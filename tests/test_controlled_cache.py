from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from step_router import cache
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

    def test_group_names_must_be_single_known_groups(self):
        for groups in ("AB", "BC", "CD", "A,,C", ""):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                build_plan(8192, 1, "groups", groups=groups)

    def test_invalid_group_cli_exits_without_traceback(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
            cache.main(["--dry-run", "--groups", "AB"])
        self.assertEqual(raised.exception.code, 2)
        self.assertNotIn("Traceback", stderr.getvalue())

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
        for earlier, later in zip(captured, captured[1:]):
            self.assertEqual(later[:len(earlier)], earlier)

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

    def test_reasoning_effort_respects_selected_model_ranges(self):
        env = {"STEP5_MODEL_ID": "step-5", "STEP37_FLASH_MODEL_ID": "step-3.7-flash"}
        for groups, effort in (("B", "xhigh"), ("A,B", "max"), ("F", "xhigh"), ("A", "extreme")):
            calls = []
            def transport(_url, model, *_args, **_kwargs):
                calls.append(model)
                return transport_result(None, model)
            with self.subTest(groups=groups, effort=effort), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError):
                    run_experiment(env, Path(tmp), groups=groups, reasoning_effort=effort, mock=True, transport=transport)
            self.assertEqual(calls, [])

        calls = []
        def transport(_url, model, *_args, **_kwargs):
            calls.append(model)
            return transport_result(None, model)
        with tempfile.TemporaryDirectory() as tmp:
            run_experiment(env, Path(tmp), groups="A", reasoning_effort="xhigh", mock=True, run_id="step5-effort", transport=transport)
        self.assertEqual(len(calls), 4)

    def test_same_provider_id_allows_single_model_groups(self):
        env = {"STEP5_MODEL_ID": "same-model", "STEP37_FLASH_MODEL_ID": "same-model"}
        for group in ("A", "B"):
            calls = []
            def transport(_url, model, *_args, **_kwargs):
                calls.append(model)
                return transport_result(None, model)
            with self.subTest(group=group), tempfile.TemporaryDirectory() as tmp:
                result = run_experiment(env, Path(tmp), groups=group, mock=True, run_id="single-" + group, transport=transport)
            self.assertEqual(result["successful"], 4)
            self.assertEqual(len(calls), 4)

    def test_same_provider_id_rejects_multi_model_plans_before_transport(self):
        env = {"STEP5_MODEL_ID": "same-model", "STEP37_FLASH_MODEL_ID": "same-model"}
        for groups in ("A,B", "B,A", "C", "D", "E", "F"):
            calls = []
            def transport(_url, model, *_args, **_kwargs):
                calls.append(model)
                return transport_result(None, model)
            with self.subTest(groups=groups), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError):
                    run_experiment(env, Path(tmp), groups=groups, mock=True, run_id="multi-" + groups.replace(",", "-"), transport=transport)
            self.assertEqual(calls, [])

    def test_f_group_estimates_tool_output_before_routing(self):
        def transport(_url, model, *_args, **_kwargs):
            result = transport_result(None, model)
            result["usage"] = {"prompt_tokens": 9231, "completion_tokens": 10, "total_tokens": 9241, "prompt_tokens_details": {"cached_tokens": 0}}
            return result
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment({}, Path(tmp), context_tokens=100, groups="F", history_mode="fixed", tool_output_turns=[3], tool_output_tokens=1024, mock=True, run_id="f-tool-estimate", transport=transport)
            rows = [json.loads(line) for line in (Path(result["folder"]) / "turns.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["model_key"] for row in rows], ["step5", "step5", "step37-flash", "step5"])
        self.assertEqual(rows[1]["estimated_cached_tokens"], 9231)
        self.assertGreaterEqual(rows[2]["estimated_input_tokens"], 9231 + 1024)
        self.assertEqual(rows[2]["estimated_cached_tokens"], 0)
        self.assertEqual(rows[2]["input_estimate_method"], "previous_prompt_plus_appended_messages")
        self.assertEqual(rows[2]["cache_estimate_method"], "previous_same_model_prompt_tokens")

    def test_missing_usage_first_turn_keeps_full_input_as_delta(self):
        calls = []
        def transport(_url, model, *_args, **_kwargs):
            calls.append(model)
            result = transport_result(None, model)
            if len(calls) == 1:
                result["usage"] = None
            return result
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment({}, Path(tmp), context_tokens=100, groups="A", history_mode="fixed", mock=True, run_id="missing-usage-1", transport=transport)
            rows = [json.loads(line) for line in (Path(result["folder"]) / "turns.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows[0]["estimated_input_delta_tokens"], rows[0]["estimated_input_tokens"])

    def test_missing_usage_second_turn_counts_only_appended_messages(self):
        calls = []
        def transport(_url, model, *_args, **_kwargs):
            calls.append(model)
            result = transport_result(None, model)
            if len(calls) <= 2:
                result["usage"] = None
            return result
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment({}, Path(tmp), context_tokens=100, groups="A", history_mode="fixed", mock=True, run_id="missing-usage-2", transport=transport)
            rows = [json.loads(line) for line in (Path(result["folder"]) / "turns.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(
            rows[1]["estimated_input_delta_tokens"],
            rows[1]["estimated_input_tokens"] - rows[0]["estimated_input_tokens"],
        )

    def test_missing_usage_third_turn_counts_only_appended_messages(self):
        calls = []
        def transport(_url, model, *_args, **_kwargs):
            calls.append(model)
            result = transport_result(None, model)
            if len(calls) <= 3:
                result["usage"] = None
            return result
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment({}, Path(tmp), context_tokens=100, groups="A", history_mode="fixed", mock=True, run_id="missing-usage-3", transport=transport)
            rows = [json.loads(line) for line in (Path(result["folder"]) / "turns.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(
            rows[2]["estimated_input_delta_tokens"],
            rows[2]["estimated_input_tokens"] - rows[1]["estimated_input_tokens"],
        )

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

    def test_dry_run_reports_effective_config_without_secrets(self):
        env = {"STEP_PLAN_API_KEY": "secret-key", "STEPTHESIS_MAX_TOKENS": "77", "STEPTHESIS_TEMPERATURE": "0.25"}
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment(env, Path(tmp), dry_run=True, target="router", groups="A,C", history_mode="fixed", task_mode="information-extraction", tool_output_turns=[3], tool_output_tokens=32, reasoning_effort="high", stream=True, run_id="dry-config")
        self.assertEqual(result["config"], {
            "target": "router",
            "groups": ["A", "C"],
            "history_mode": "fixed",
            "task_mode": "information-extraction",
            "tool_output_turns": [3],
            "tool_output_tokens": 32,
            "reasoning_effort": "high",
            "stream": True,
            "max_tokens": 77,
            "temperature": 0.25,
        })
        self.assertNotIn("secret-key", json.dumps(result))

    def test_run_json_reports_effective_config_without_secrets(self):
        env = {"STEP_PLAN_API_KEY": "secret-key", "STEPTHESIS_MAX_TOKENS": "77", "STEPTHESIS_TEMPERATURE": "0.25"}
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment(env, Path(tmp), groups="A", mock=True, run_id="run-config")
            metadata = json.loads((Path(result["folder"]) / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["max_tokens"], 77)
        self.assertEqual(metadata["temperature"], 0.25)
        self.assertEqual(metadata["groups"], ["A"])
        self.assertNotIn("secret-key", json.dumps(metadata))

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
