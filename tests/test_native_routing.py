from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from step_router.router import render_config, validate_rendered_backends

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).with_name("fixtures") / "routing_cases.json"

MOCK_ENV = {
    "STEP_PLAN_BASE_URL": "http://host.docker.internal:18080/step_plan/v1",
    "STEP_PLAN_PROTOCOL": "http",
    "STEP_PLAN_API_KEY": "validation-only",
    "STEP5_MODEL_ID": "mock-step-5",
    "STEP37_FLASH_MODEL_ID": "mock-flash",
}


def load_cases() -> list[dict]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def recipe_block(text: str, name: str) -> str:
    marker = f"  - name: {name}\n"
    start = text.index(marker) + len(marker)
    match = re.search(r"^  - name: ", text[start:], flags=re.MULTILINE)
    end = start + match.start() if match else len(text)
    return text[start:end]


class RoutingFixtureTests(unittest.TestCase):
    def test_fixture_has_at_least_thirty_deterministic_cases(self):
        cases = load_cases()
        self.assertGreaterEqual(len(cases), 30)
        self.assertEqual(len({case["case_id"] for case in cases}), len(cases))

    def test_fixture_required_fields_and_values(self):
        required = {
            "case_id", "category", "messages", "requested_model",
            "expected_logical_model", "expected_provider_model",
            "expected_decision", "rationale",
        }
        decisions = {
            "flash-simple", "step5-complex", "step5-long-history", "step5-history",
            "step5-tool-loop", "step5-default", "step5-static", "flash-static",
        }
        for case in load_cases():
            with self.subTest(case=case["case_id"]):
                self.assertTrue(required.issubset(case))
                self.assertIn(case["expected_logical_model"], {"step5", "step37-flash"})
                self.assertIn(case["expected_decision"], decisions)
                self.assertTrue(case["messages"])

    def test_fixture_covers_required_categories(self):
        categories = {case["category"] for case in load_cases()}
        self.assertTrue({
            "simple_zh", "simple_en", "complex_zh", "complex_en",
            "conflict", "fallback", "tools", "explicit", "legacy",
            "effort", "custom_provider_id", "context",
        }.issubset(categories))

    def test_fixture_includes_long_context_conflict(self):
        cases = [case for case in load_cases() if case["category"] == "context"]
        self.assertTrue(cases)
        self.assertTrue(any(case.get("context_padding_chars", 0) >= 65536 for case in cases))
        self.assertTrue(any(case["expected_decision"] == "step5-long-history" for case in cases))

    def test_dynamic_cases_use_the_same_auto_entrypoint(self):
        dynamic = [case for case in load_cases() if case["requested_model"] == "step-router"]
        self.assertTrue(dynamic)
        self.assertEqual({case["requested_model"] for case in dynamic}, {"step-router"})

    def test_effort_fixture_does_not_claim_auto_xhigh_or_max_support(self):
        auto_efforts = {
            case["reasoning_effort"] for case in load_cases()
            if case["requested_model"] == "step-router" and "reasoning_effort" in case
        }
        self.assertEqual(auto_efforts, {"low", "medium", "high"})


class NativeRoutingConfigTests(unittest.TestCase):
    def render(self, env: dict[str, str] | None = None) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "router.runtime.yaml"
            render_config(ROOT / "config" / "router.yaml", output, env or MOCK_ENV)
            return output.read_text(encoding="utf-8")

    def test_new_entrypoints_are_present(self):
        text = self.render()
        self.assertIn("model_names: [step-router]", text)
        self.assertIn("model_names: [step-5-explicit]", text)
        self.assertIn("model_names: [step-3.7-flash-explicit]", text)

    def test_legacy_entrypoints_are_unchanged(self):
        text = self.render()
        self.assertIn("model_names: [step-router-v2, vllm-sr/auto, stepthesis/step5]", text)
        self.assertIn("model_names: [stepthesis/step37-flash]", text)

    def test_native_recipe_uses_only_native_signals(self):
        text = self.render()
        block = recipe_block(text, "native-routing")
        self.assertIn("keywords:", block)
        self.assertIn("conversation:", block)
        self.assertIn("context:", block)
        self.assertNotIn("embedding", block.lower())
        self.assertNotIn("systemone", block.lower())

    def test_complex_rule_has_priority_over_simple_rule(self):
        text = self.render()
        block = recipe_block(text, "native-routing")
        complex_priority = int(re.search(r"^      - name: step5-complex\n\s+description:.*?\n\s+priority: (\d+)", block, re.S | re.M).group(1))
        simple_priority = int(re.search(r"^      - name: flash-simple\n\s+description:.*?\n\s+priority: (\d+)", block, re.S | re.M).group(1))
        self.assertGreater(complex_priority, simple_priority)

    def test_native_recipe_does_not_set_reasoning_effort(self):
        block = recipe_block(self.render(), "native-routing")
        self.assertNotIn("reasoning_effort", block)
        self.assertNotIn("use_reasoning", block)

    def test_production_template_does_not_enable_debug_any(self):
        self.assertNotIn("debug: any", self.render())

    def test_custom_provider_model_ids_are_rendered(self):
        text = self.render()
        self.assertIn('provider_model_id: "mock-step-5"', text)
        self.assertIn('provider_model_id: "mock-flash"', text)

    def test_duplicate_provider_model_ids_are_rejected_without_runtime_file(self):
        env = {
            **MOCK_ENV,
            "STEP5_MODEL_ID": "same-model",
            "STEP37_FLASH_MODEL_ID": "same-model",
        }
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "router.runtime.yaml"
            with self.assertRaises(ValueError):
                render_config(ROOT / "config" / "router.yaml", output, env)
            self.assertFalse(output.exists())

    def test_provider_model_ids_cannot_match_entrypoint_model_names(self):
        entrypoint_names = (
            "step-router-v2",
            "vllm-sr/auto",
            "stepthesis/step5",
            "stepthesis/step37-flash",
            "step-router",
            "step-5-explicit",
            "step-3.7-flash-explicit",
        )
        for id_env in ("STEP5_MODEL_ID", "STEP37_FLASH_MODEL_ID"):
            for model_name in entrypoint_names:
                with self.subTest(id_env=id_env, model_name=model_name):
                    env = dict(MOCK_ENV)
                    env[id_env] = model_name
                    with tempfile.TemporaryDirectory() as tmp:
                        output = Path(tmp) / "router.runtime.yaml"
                        with self.assertRaises(ValueError):
                            render_config(ROOT / "config" / "router.yaml", output, env)
                        self.assertFalse(output.exists())

    def test_all_backend_endpoints_use_the_rendered_base_url(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "router.runtime.yaml"
            render_config(ROOT / "config" / "router.yaml", output, MOCK_ENV)
            validate_rendered_backends(output, MOCK_ENV["STEP_PLAN_BASE_URL"])
            text = output.read_text(encoding="utf-8")
        endpoints = re.findall(r"^\s+endpoint:\s*(.+)$", text, flags=re.MULTILINE)
        self.assertEqual(len(endpoints), 2)
        self.assertEqual({value.strip('"\'') for value in endpoints}, {MOCK_ENV["STEP_PLAN_BASE_URL"]})

    def test_backend_validator_rejects_mismatched_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "router.runtime.yaml"
            output.write_text(
                "providers:\n  models:\n    - name: bad\n      backend_refs:\n"
                "        - endpoint: https://api.stepfun.com/v1\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                validate_rendered_backends(output, MOCK_ENV["STEP_PLAN_BASE_URL"])

    def test_backend_validator_accepts_exact_production_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "router.runtime.yaml"
            output.write_text(
                "providers:\n  models:\n    - name: step5\n      backend_refs:\n"
                "        - endpoint: https://api.stepfun.com/step_plan/v1\n",
                encoding="utf-8",
            )
            validate_rendered_backends(output, "https://api.stepfun.com/step_plan/v1")


if __name__ == "__main__":
    unittest.main()
