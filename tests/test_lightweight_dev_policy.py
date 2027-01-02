from __future__ import annotations

import copy
import hashlib
import io
import json
import re
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from scripts import integration_mock
from scripts.mock_step_plan import (
    MockStepPlanHandler,
    RequestLimiter,
    authorization_fingerprint,
    build_mock_response,
    build_messages_response,
)
from step_router import router
from step_router.router import render_config, start_router

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).with_name("fixtures") / "lightweight_dev_routing_cases.json"
R1_FIXTURE = Path(__file__).with_name("fixtures") / "lightweight_dev_r1_cases.json"
R5_FIXTURE = Path(__file__).with_name("fixtures") / "lightweight_dev_r5_cases.json"
BASELINE_FIXTURE = Path(__file__).with_name("fixtures") / "routing_cases.json"
MOCK_ENV = {
    "STEP_PLAN_BASE_URL": "http://host.docker.internal:18080/step_plan/v1",
    "STEP_PLAN_PROTOCOL": "http",
    "STEP_PLAN_API_KEY": "validation-only",
    "STEP5_MODEL_ID": "mock-step-5",
    "STEP37_FLASH_MODEL_ID": "mock-flash",
}


def load_cases() -> list[dict]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def load_r1_cases() -> list[dict]:
    return json.loads(R1_FIXTURE.read_text(encoding="utf-8"))


def load_r5_cases() -> list[dict]:
    return json.loads(R5_FIXTURE.read_text(encoding="utf-8"))


def render(policy: str = "baseline", profile: str = "openai") -> str:
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "router.runtime.yaml"
        render_config(ROOT / "config" / "router.yaml", output, MOCK_ENV, profile=profile, policy=policy)
        return output.read_text(encoding="utf-8")


def native_recipe(text: str) -> dict:
    import yaml

    config = yaml.safe_load(text)
    return next(recipe for recipe in config["recipes"] if recipe["name"] == "native-routing")


def decision_priorities(recipe: dict) -> dict[str, int]:
    return {decision["name"]: decision["priority"] for decision in recipe["decisions"]}


def router_split_messages(body: dict) -> list[dict]:
    messages: list[dict] = []
    for message in body["messages"]:
        role = message.get("role")
        content = message.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": [{"type": "text", "text": content}]})
            continue
        if not isinstance(content, list):
            raise AssertionError("test helper expects string or block list content")
        index = 0
        tool_results: list[dict] = []
        while (
            index < len(content)
            and isinstance(content[index], dict)
            and content[index].get("type") == "tool_result"
        ):
            block = content[index]
            new_block: dict = {
                "type": "tool_result",
                "tool_use_id": block["tool_use_id"],
                "content": [{"type": "text", "text": block["content"]}],
            }
            if "is_error" in block:
                new_block["is_error"] = block["is_error"]
            tool_results.append(new_block)
            index += 1
        trailing = content[index:]
        if tool_results:
            for block in tool_results:
                messages.append({"role": role, "content": [block]})
            if trailing:
                messages.append({"role": role, "content": copy.deepcopy(trailing)})
        else:
            messages.append({"role": role, "content": copy.deepcopy(content)})
    return messages


def static_keyword_match(keyword: str, text: str) -> bool:
    keyword = keyword.lower()
    if re.fullmatch(r"[a-z0-9][a-z0-9 ._\-/]*", keyword):
        pattern = r"(?<![a-z0-9])" + re.escape(keyword) + r"(?![a-z0-9])"
        return re.search(pattern, text) is not None
    return keyword in text


def static_fixture_route(case: dict, recipe: dict) -> tuple[str | None, str | None]:
    requested = case["requested_model"]
    if requested != "step-router":
        if requested in ("step-3.7-flash-explicit", "stepthesis/step37-flash"):
            return "step37-flash", "flash-static"
        return "step5", "step5-static"
    text = "\n".join(
        message["content"]
        for message in case["messages"]
        if message.get("role") == "user" and isinstance(message.get("content"), str)
    ).lower()
    signals: dict[str, bool] = {}
    for rule in recipe["signals"].get("keywords", []):
        operator = rule.get("operator", "OR")
        hits = [static_keyword_match(keyword, text) for keyword in rule.get("keywords", [])]
        if operator == "OR":
            signals[rule["name"]] = any(hits)
        elif operator == "AND":
            signals[rule["name"]] = all(hits)
        elif operator == "NOR":
            signals[rule["name"]] = not any(hits)
        else:
            raise AssertionError(f"unsupported keyword operator {operator!r}")
    active_tool_loop = False
    seen_tool_call = False
    for message in case["messages"]:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            seen_tool_call = True
        if seen_tool_call and message.get("role") == "tool":
            active_tool_loop = True
            break
    conversation = {"active-tool-loop": active_tool_loop}
    context = {"long-context": int(case.get("context_padding_chars", 0)) > 0}

    def condition(item: dict) -> bool:
        kind = item.get("type")
        name = item.get("name")
        if kind == "keyword":
            return signals.get(name, False)
        if kind == "conversation":
            return conversation.get(name, False)
        if kind == "context":
            return context.get(name, False)
        raise AssertionError(f"unsupported condition type {kind!r}")

    for decision in sorted(recipe["decisions"], key=lambda item: item["priority"], reverse=True):
        rules = decision.get("rules", {})
        if "type" in rules:
            matched = condition(rules)
        else:
            values = [condition(item) for item in rules.get("conditions", [])]
            operator = rules.get("operator", "AND")
            if operator == "AND":
                matched = all(values)
            elif operator == "OR":
                matched = any(values)
            elif operator == "NOR":
                matched = not any(values)
            else:
                raise AssertionError(f"unsupported decision operator {operator!r}")
        if matched:
            return decision["modelRefs"][0]["model"], decision["name"]
    return None, None


class DevMatrixFixtureTests(unittest.TestCase):
    def test_fixture_is_synthetic_and_large_enough(self):
        cases = load_cases()
        self.assertGreaterEqual(len(cases), 36)
        self.assertLessEqual(len(cases), 64)
        self.assertEqual(len({case["case_id"] for case in cases}), len(cases))

    def test_fixture_required_fields(self):
        required = {
            "case_id", "category", "messages", "requested_model",
            "baseline", "candidate", "allow_flash", "must_step5",
            "provided_context", "expects_tools", "rationale",
        }
        models = {"step5", "step37-flash"}
        decisions = {
            "step5-complex", "step5-long-history", "step5-tool-loop", "step5-history",
            "step5-default", "step5-static", "flash-static", "flash-simple",
            "flash-dev-light", "step5-long-context-flash", "step5-long-context-dev",
        }
        for case in load_cases():
            with self.subTest(case=case["case_id"]):
                self.assertTrue(required.issubset(case))
                self.assertTrue(case["messages"])
                self.assertTrue(case["rationale"])
                self.assertIsInstance(case["allow_flash"], bool)
                self.assertIsInstance(case["must_step5"], bool)
                for policy in ("baseline", "candidate"):
                    expectation = case[policy]
                    self.assertIn(expectation["logical_model"], models)
                    self.assertTrue(expectation["acceptable_decisions"])
                    self.assertTrue(set(expectation["acceptable_decisions"]).issubset(decisions))
                if case["must_step5"]:
                    self.assertFalse(case["allow_flash"])
                    self.assertEqual(case["candidate"]["logical_model"], "step5")

    def test_fixture_covers_required_scenario_categories(self):
        categories = {case["category"] for case in load_cases()}
        self.assertTrue({
            "dev_text_provided", "dev_config_query", "dev_code_explain", "dev_b2_read",
            "dev_edit", "complex_zh", "complex_en", "negation", "history",
            "long_context", "tools", "mixed_language", "explicit", "legacy", "uncertain",
        }.issubset(categories))

    def test_fixture_has_held_out_subset(self):
        held_out = [case for case in load_cases() if case.get("held_out")]
        self.assertGreaterEqual(len(held_out), 6)
        self.assertTrue(all(case["category"] == "held_out" for case in held_out))
        for case in held_out:
            with self.subTest(case=case["case_id"]):
                self.assertEqual(
                    case["candidate"]["logical_model"] == "step37-flash",
                    case["allow_flash"],
                )

    def test_fixture_keeps_baseline_cases_separate(self):
        baseline = json.loads(BASELINE_FIXTURE.read_text(encoding="utf-8"))
        self.assertEqual(len(baseline), 53)
        self.assertFalse({case["case_id"] for case in baseline} & {case["case_id"] for case in load_cases()})

    def test_fixture_includes_tool_loop_variants(self):
        cases = {case["case_id"]: case for case in load_cases()}
        for case_id in (
            "tools-declared-dev-light", "tool-loop-read-success",
            "tool-loop-read-error", "tool-loop-parallel", "tool-loop-retry",
            "tool-loop-keywords-result", "conversation-history-no-loop",
        ):
            with self.subTest(case=case_id):
                case = cases[case_id]
                if case_id in {"tools-declared-dev-light", "conversation-history-no-loop"}:
                    self.assertFalse(case["must_step5"])
                else:
                    self.assertTrue(case["must_step5"])
                    self.assertEqual(case["candidate"]["logical_model"], "step5")

    def test_fixture_excludes_protocol_invalid_request_shapes(self):
        all_cases = load_cases() + load_r1_cases() + load_r5_cases()
        case_ids = {case["case_id"] for case in all_cases}
        # Router v0.5.0 rejects unanswered tool calls and empty user content with HTTP 400.
        self.assertNotIn("tool-loop-assistant-call", case_ids)
        self.assertNotIn("empty-user-tool-result", case_ids)
        self.assertNotIn("protocols", {key for case in all_cases for key in case})

    def test_r1_regression_fixture_is_separate_and_frozen(self):
        original = load_cases()
        r1 = load_r1_cases()
        self.assertEqual(len(original), 62)
        self.assertGreaterEqual(len(r1), 20)
        self.assertEqual(len({case["case_id"] for case in r1}), len(r1))
        self.assertFalse({case["case_id"] for case in original} & {case["case_id"] for case in r1})
        baseline = json.loads(BASELINE_FIXTURE.read_text(encoding="utf-8"))
        self.assertFalse({case["case_id"] for case in baseline} & {case["case_id"] for case in r1})
        self.assertTrue(all(case.get("group") == "r1" for case in r1))
        categories = {case["category"] for case in r1}
        self.assertTrue({"r1_review", "r1_operation", "r1_positive", "r1_tools"}.issubset(categories))
        for case in r1:
            with self.subTest(case=case["case_id"]):
                self.assertTrue(case["messages"])
                self.assertTrue(case["rationale"])
                if case["must_step5"]:
                    self.assertFalse(case["allow_flash"])
                    self.assertEqual(case["candidate"]["logical_model"], "step5")
                if case["category"] == "r1_positive":
                    self.assertTrue(case["allow_flash"])
                    self.assertFalse(case["must_step5"])
                    self.assertEqual(case["candidate"]["logical_model"], "step37-flash")

    def test_r5_regression_fixture_is_separate_and_frozen(self):
        original = load_cases()
        r1 = load_r1_cases()
        r5 = load_r5_cases()
        self.assertEqual(len(r5), 12)
        self.assertEqual(len({case["case_id"] for case in r5}), len(r5))
        existing = {case["case_id"] for case in original + r1}
        self.assertFalse(existing & {case["case_id"] for case in r5})
        baseline = json.loads(BASELINE_FIXTURE.read_text(encoding="utf-8"))
        self.assertFalse({case["case_id"] for case in baseline} & {case["case_id"] for case in r5})
        self.assertTrue(all(case.get("group") == "r5" for case in r5))
        required = {
            "case_id", "group", "category", "messages", "requested_model",
            "baseline", "candidate", "allow_flash", "must_step5",
            "provided_context", "expects_tools", "rationale",
        }
        categories = {case["category"] for case in r5}
        self.assertTrue({"r5_file_operation", "dev_b2_read", "r5_positive"}.issubset(categories))
        for case in r5:
            with self.subTest(case=case["case_id"]):
                self.assertTrue(required.issubset(case))
                self.assertTrue(case["messages"])
                self.assertTrue(case["rationale"])
                self.assertIsInstance(case["allow_flash"], bool)
                self.assertIsInstance(case["must_step5"], bool)
                if case["must_step5"]:
                    self.assertFalse(case["allow_flash"])
                    self.assertEqual(case["candidate"]["logical_model"], "step5")
                if case["category"] == "r5_positive":
                    self.assertTrue(case["allow_flash"])
                    self.assertFalse(case["must_step5"])
                    self.assertEqual(case["candidate"]["logical_model"], "step37-flash")
                    self.assertEqual(case["candidate"]["acceptable_decisions"], ["flash-dev-light"])
                if case["category"] == "dev_b2_read":
                    self.assertFalse(case["must_step5"])
                    self.assertFalse(case["allow_flash"])
                    self.assertFalse(case["provided_context"])
                    self.assertTrue(case["expects_tools"])
                    self.assertEqual(case["candidate"]["logical_model"], "step5")
        r5_ids = {case["case_id"] for case in r5}
        for case_id in (
            "r5-write-path-zh", "r5-read-existing-config-zh", "r5-read-following-file-en",
            "r5-edit-readme-en", "r5-format-save-en", "r5-update-readme-en",
            "r5-pos-list-inline-defaults-zh", "r5-pos-draft-changelog-en",
        ):
            self.assertIn(case_id, r5_ids)
        self.assertEqual(
            sum(1 for case in r5 if case.get("optional_tools")), 4,
        )

    def test_loaded_dev_cases_cover_original_r1_and_r5_groups(self):
        cases = integration_mock.load_dev_cases()
        self.assertEqual(len(cases), len(load_cases()) + len(load_r1_cases()) + len(load_r5_cases()))
        groups = {}
        for case in cases:
            groups.setdefault(case["group"], []).append(case["case_id"])
        self.assertEqual(len(groups["original"]), 62)
        self.assertEqual(len(groups["r1"]), len(load_r1_cases()))
        self.assertEqual(len(groups["r5"]), len(load_r5_cases()))


class CandidatePolicyRenderingTests(unittest.TestCase):
    def test_baseline_render_is_default_and_unchanged(self):
        default = render()
        explicit = render("baseline")
        self.assertEqual(default, explicit)
        self.assertNotIn("flash-dev-light", default)
        self.assertNotIn("dev-provided", default)
        self.assertEqual(default.count("api_key_env: STEP_PLAN_API_KEY"), 2)

    def test_candidate_render_adds_signals_and_decisions(self):
        recipe = native_recipe(render("lightweight-dev"))
        signals = {rule["name"]: rule for rule in recipe["signals"]["keywords"]}
        for name in ("dev-provided", "dev-light-task", "dev-guard"):
            self.assertIn(name, signals)
        self.assertEqual(signals["dev-provided"]["operator"], "OR")
        self.assertEqual(signals["dev-light-task"]["operator"], "OR")
        self.assertEqual(signals["dev-guard"]["operator"], "NOR")
        priorities = decision_priorities(recipe)
        self.assertEqual(priorities["flash-dev-light"], 150)
        self.assertEqual(priorities["step5-long-context-flash"], 311)
        self.assertEqual(priorities["step5-long-context-dev"], 310)

    def test_candidate_preserves_priority_protections(self):
        recipe = native_recipe(render("lightweight-dev"))
        priorities = decision_priorities(recipe)
        order = [
            "step5-complex", "step5-long-history", "step5-tool-loop",
            "step5-long-context-flash", "step5-long-context-dev", "step5-history",
            "flash-simple", "flash-dev-light", "step5-default",
        ]
        values = [priorities[name] for name in order]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertEqual(len(values), len(set(values)))

    def test_candidate_extends_complex_signal_without_dropping_baseline_keywords(self):
        baseline = {rule["name"]: rule for rule in native_recipe(render())["signals"]["keywords"]}
        candidate = {
            rule["name"]: rule for rule in native_recipe(render("lightweight-dev"))["signals"]["keywords"]
        }
        baseline_complex = baseline["step5-complex"]["keywords"]
        candidate_complex = candidate["step5-complex"]["keywords"]
        self.assertTrue(set(baseline_complex).issubset(candidate_complex))
        for keyword in (
            "兼容性", "修复", "跨版本", "为什么", "why", "regression", "compatibility",
            "test failures", "unit test", "review the", "risk", "risks", "delete",
            "删除", "写回", "评审", "风险", "原有行为", "运行测试",
        ):
            self.assertIn(keyword, candidate_complex)
        self.assertNotIn("fix", candidate_complex)
        self.assertNotIn("test", candidate_complex)
        self.assertNotIn("实现", candidate_complex)
        self.assertEqual(
            candidate["step5-history"]["keywords"], baseline["step5-history"]["keywords"],
        )
        self.assertEqual(candidate["flash-simple"]["keywords"], baseline["flash-simple"]["keywords"])

    def test_r1_operation_terms_do_not_match_baseline_fixture_requests(self):
        cases = json.loads(BASELINE_FIXTURE.read_text(encoding="utf-8"))
        texts = []
        for case in cases:
            for message in case["messages"]:
                content = message.get("content")
                if isinstance(content, str):
                    texts.append(content)
        joined = "\n".join(texts).lower()
        for term in ("review the", "risk", "risks", "delete", "删除", "写回", "评审", "原有行为", "运行测试"):
            with self.subTest(term=term):
                self.assertNotIn(term, joined)

    def test_candidate_decisions_reference_expected_models_and_conditions(self):
        recipe = native_recipe(render("lightweight-dev"))
        decisions = {decision["name"]: decision for decision in recipe["decisions"]}
        dev = decisions["flash-dev-light"]
        self.assertEqual(dev["modelRefs"], [{"model": "step37-flash"}])
        self.assertEqual(dev["rules"]["operator"], "AND")
        self.assertEqual(
            {condition["name"] for condition in dev["rules"]["conditions"]},
            {"dev-provided", "dev-light-task", "dev-guard"},
        )
        for name in ("step5-long-context-flash", "step5-long-context-dev"):
            self.assertEqual(decisions[name]["modelRefs"], [{"model": "step5"}])
            self.assertEqual(decisions[name]["rules"]["operator"], "AND")
        long_dev = decisions["step5-long-context-dev"]["rules"]["conditions"]
        self.assertIn({"type": "context", "name": "long-context"}, long_dev)

    def test_candidate_keeps_profiles_in_sync(self):
        openai = render("lightweight-dev", "openai")
        messages = render("lightweight-dev", "messages")
        self.assertEqual(native_recipe(openai), native_recipe(messages))
        self.assertEqual(openai.count("api_key_env: STEP_PLAN_API_KEY"), 2)
        self.assertEqual(messages.count("api_key_env: STEP_PLAN_API_KEY"), 2)

    def test_candidate_only_changes_native_routing_recipe(self):
        import yaml

        baseline = yaml.safe_load(render())
        candidate = yaml.safe_load(render("lightweight-dev"))
        self.assertEqual(candidate["entrypoints"], baseline["entrypoints"])
        self.assertEqual(candidate["providers"], baseline["providers"])
        self.assertEqual(candidate["listeners"], baseline["listeners"])
        self.assertEqual(candidate["version"], baseline["version"])
        baseline_recipes = {recipe["name"]: recipe for recipe in baseline["recipes"]}
        candidate_recipes = {recipe["name"]: recipe for recipe in candidate["recipes"]}
        self.assertEqual(set(candidate_recipes), set(baseline_recipes))
        for name in baseline_recipes:
            if name != "native-routing":
                self.assertEqual(candidate_recipes[name], baseline_recipes[name], name)

    def test_r1_counterexample_terms_are_protected_by_complex_signal(self):
        candidate = {
            rule["name"]: rule for rule in native_recipe(render("lightweight-dev"))["signals"]["keywords"]
        }
        complex_keywords = [keyword.lower() for keyword in candidate["step5-complex"]["keywords"]]
        for case in load_r1_cases():
            if case["category"] not in {"r1_review", "r1_operation"}:
                continue
            with self.subTest(case=case["case_id"]):
                text = case["messages"][-1]["content"].lower()
                self.assertTrue(
                    any(keyword in text for keyword in complex_keywords),
                    f"{case['case_id']} has no candidate complex protection term",
                )

    def test_r1_positive_cases_do_not_contain_new_complex_terms(self):
        new_terms = (
            "review the", "risk", "delete", "删除", "写回", "评审", "风险",
            "原有行为", "行为变化", "运行测试", "write it back", "write back",
        )
        for case in load_r1_cases():
            if case["category"] != "r1_positive":
                continue
            with self.subTest(case=case["case_id"]):
                text = case["messages"][-1]["content"].lower()
                for term in new_terms:
                    self.assertNotIn(term, text, f"{case['case_id']} unexpectedly contains {term}")

    def test_must_step5_cases_expect_step5_only(self):
        cases = load_cases() + load_r1_cases() + load_r5_cases()
        must_step5 = [case for case in cases if case["must_step5"]]
        self.assertEqual(len([case for case in load_cases() if case["must_step5"]]), 24)
        self.assertGreaterEqual(len(must_step5), 24)
        r5_must = [case for case in load_r5_cases() if case["must_step5"]]
        self.assertEqual(len(r5_must), 6)
        for case in must_step5:
            with self.subTest(case=case["case_id"]):
                self.assertFalse(case["allow_flash"])
                self.assertEqual(case["candidate"]["logical_model"], "step5")
                self.assertTrue(all(
                    decision.startswith("step5")
                    for decision in case["candidate"]["acceptable_decisions"]
                ))

    def test_protected_groups_remain_present(self):
        cases = load_cases() + load_r1_cases() + load_r5_cases()
        tool_loop = [
            case for case in cases
            if case["must_step5"] and case["candidate"]["acceptable_decisions"] == ["step5-tool-loop"]
        ]
        history = [case for case in cases if case["category"] == "history"]
        long_context = [case for case in cases if case["category"] == "long_context"]
        b2 = [case for case in cases if case["category"] == "dev_b2_read"]
        self.assertEqual(len(tool_loop), 8)
        self.assertEqual(len(history), 2)
        self.assertEqual(len(long_context), 3)
        self.assertEqual(len(b2), 6)
        for case in tool_loop + history + long_context + b2:
            with self.subTest(case=case["case_id"]):
                self.assertEqual(case["candidate"]["logical_model"], "step5")

    def test_r5_file_operation_keywords_are_protected_at_complex_and_guard(self):
        recipe = native_recipe(render("lightweight-dev"))
        signals = {rule["name"]: rule for rule in recipe["signals"]["keywords"]}
        complex_keywords = {keyword.lower() for keyword in signals["step5-complex"]["keywords"]}
        guard_keywords = {keyword.lower() for keyword in signals["dev-guard"]["keywords"]}
        required = (
            "写入", "保存到", "保存至", "编辑", "读取项目", "读取文件",
            "save it to", "save to", "write to", "edit readme", "update readme",
            "read the following file", "read the following",
        )
        for keyword in required:
            with self.subTest(keyword=keyword):
                self.assertIn(keyword, complex_keywords)
                self.assertIn(keyword, guard_keywords)
        for weak in ("现有配置", "已有配置", "现有日志", "已有日志", "the following"):
            with self.subTest(weak=weak):
                self.assertNotIn(weak, {k.lower() for k in signals["dev-provided"]["keywords"]})
        for positive_marker in ("following notes", "following short function"):
            self.assertIn(positive_marker, {k.lower() for k in signals["dev-provided"]["keywords"]})
        for forbidden in ("read", "write", "edit", "update", "读取", "更新"):
            with self.subTest(forbidden=forbidden):
                self.assertNotIn(forbidden, complex_keywords)
                self.assertNotIn(forbidden, guard_keywords)

    def test_static_routes_match_all_fixture_expectations(self):
        cases = load_cases() + load_r1_cases() + load_r5_cases()
        for policy, key in (("baseline", "baseline"), ("lightweight-dev", "candidate")):
            recipe = native_recipe(render(policy))
            for case in cases:
                with self.subTest(policy=policy, case=case["case_id"]):
                    model, decision = static_fixture_route(case, recipe)
                    expected = case[key]
                    self.assertEqual(model, expected["logical_model"])
                    self.assertIn(decision, expected["acceptable_decisions"])

    def test_candidate_does_not_enable_debug_any_or_reasoning_controls(self):
        text = render("lightweight-dev")
        self.assertNotIn("debug: any", text)
        self.assertNotIn("reasoning_effort", text)
        self.assertNotIn("use_reasoning", text)
        self.assertNotIn("validation-only", text)

    def test_candidate_changes_config_identity(self):
        baseline = hashlib.sha256(render().encode("utf-8")).hexdigest()
        candidate = hashlib.sha256(render("lightweight-dev").encode("utf-8")).hexdigest()
        self.assertNotEqual(baseline, candidate)

    def test_unknown_policy_is_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "router.runtime.yaml"
            with self.assertRaisesRegex(ValueError, "policy"):
                render_config(ROOT / "config" / "router.yaml", output, MOCK_ENV, policy="unknown")
            self.assertFalse(output.exists())


class PolicyOverlayValidationTests(unittest.TestCase):
    def render_with_overlay(self, overlay_text: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            overlay_dir = Path(tmp) / "policies"
            overlay_dir.mkdir()
            (overlay_dir / "lightweight-dev.yaml").write_text(overlay_text, encoding="utf-8")
            output = Path(tmp) / "router.runtime.yaml"
            with patch.object(router, "POLICY_DIR", overlay_dir):
                render_config(ROOT / "config" / "router.yaml", output, MOCK_ENV, policy="lightweight-dev")

    def base_overlay(self) -> dict:
        import yaml

        return yaml.safe_load((ROOT / "config" / "policies" / "lightweight-dev.yaml").read_text(encoding="utf-8"))

    def dump(self, overlay: dict) -> str:
        import yaml

        return yaml.safe_dump(overlay, sort_keys=False, allow_unicode=True)

    def test_rejects_mismatched_overlay_name(self):
        overlay = self.base_overlay()
        overlay["name"] = "other"
        with self.assertRaisesRegex(ValueError, "name"):
            self.render_with_overlay(self.dump(overlay))

    def test_rejects_unknown_extended_signal(self):
        overlay = self.base_overlay()
        overlay["extend_keyword_signals"] = {"missing-signal": ["x"]}
        with self.assertRaisesRegex(ValueError, "unknown keyword signal"):
            self.render_with_overlay(self.dump(overlay))

    def test_rejects_duplicate_signal_name(self):
        overlay = self.base_overlay()
        overlay["add_keyword_signals"][0]["name"] = "flash-simple"
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.render_with_overlay(self.dump(overlay))

    def test_rejects_unsupported_signal_operator(self):
        overlay = self.base_overlay()
        overlay["add_keyword_signals"][0]["operator"] = "XOR"
        with self.assertRaisesRegex(ValueError, "operator"):
            self.render_with_overlay(self.dump(overlay))

    def test_rejects_priority_collision(self):
        overlay = self.base_overlay()
        overlay["add_decisions"][0]["priority"] = 400
        with self.assertRaisesRegex(ValueError, "priority"):
            self.render_with_overlay(self.dump(overlay))

    def test_rejects_duplicate_decision_name(self):
        overlay = self.base_overlay()
        overlay["add_decisions"][0]["name"] = "flash-simple"
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.render_with_overlay(self.dump(overlay))

    def test_rejects_undeclared_signal_reference(self):
        overlay = self.base_overlay()
        overlay["add_decisions"][-1]["rules"]["conditions"][0]["name"] = "missing-signal"
        with self.assertRaisesRegex(ValueError, "undeclared keyword signal"):
            self.render_with_overlay(self.dump(overlay))

    def test_rejects_unsupported_condition_type(self):
        overlay = self.base_overlay()
        overlay["add_decisions"][-1]["rules"]["conditions"][0]["type"] = "metadata"
        with self.assertRaisesRegex(ValueError, "unsupported signal type"):
            self.render_with_overlay(self.dump(overlay))


class StartRouterPolicyTests(unittest.TestCase):
    def test_start_router_forwards_policy_and_pull_never(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_dir = Path(tmp)
            results = [
                # missing container
                __import__("subprocess").CompletedProcess([], 1, stdout="", stderr="Error: No such object: c"),
                __import__("subprocess").CompletedProcess([], 0, stdout="container-id", stderr=""),
            ]
            with patch("step_router.router.render_config", return_value=config_dir / "router.runtime.yaml") as render, patch(
                "step_router.router._docker", side_effect=results,
            ) as docker, redirect_stdout(io.StringIO()):
                self.assertEqual(start_router(
                    {"STEP_PLAN_API_KEY": "secret-key"},
                    "candidate-container",
                    config_dir=config_dir,
                    policy="lightweight-dev",
                    pull="never",
                ), 0)
            self.assertEqual(render.call_args.kwargs["policy"], "lightweight-dev")
            command = docker.call_args_list[1].args[0]
            self.assertIn("--pull", command)
            self.assertEqual(command[command.index("--pull") + 1], "never")

    def test_start_router_default_keeps_baseline_and_no_pull_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_dir = Path(tmp)
            results = [
                __import__("subprocess").CompletedProcess([], 1, stdout="", stderr="Error: No such object: c"),
                __import__("subprocess").CompletedProcess([], 0, stdout="container-id", stderr=""),
            ]
            with patch("step_router.router.render_config", return_value=config_dir / "router.runtime.yaml") as render, patch(
                "step_router.router._docker", side_effect=results,
            ) as docker, redirect_stdout(io.StringIO()):
                self.assertEqual(start_router(
                    {"STEP_PLAN_API_KEY": "secret-key"}, "baseline-container", config_dir=config_dir,
                ), 0)
            self.assertEqual(render.call_args.kwargs["policy"], "baseline")
            command = docker.call_args_list[1].args[0]
            self.assertNotIn("--pull", command)


class IntegrationDevMatrixHelperTests(unittest.TestCase):
    def test_policy_expectation_selects_baseline_or_candidate(self):
        case = {
            "baseline": {"logical_model": "step5", "acceptable_decisions": ["step5-default"]},
            "candidate": {"logical_model": "step37-flash", "acceptable_decisions": ["flash-dev-light"]},
        }
        self.assertEqual(integration_mock.policy_expectation(case, "baseline"), case["baseline"])
        self.assertEqual(integration_mock.policy_expectation(case, "lightweight-dev"), case["candidate"])

    def test_messages_conversion_maps_tools_and_tool_results(self):
        case = {
            "case_id": "convert",
            "requested_model": "step-router",
            "messages": [
                {"role": "user", "content": "Explain the short function below."},
                {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
                }]},
                {"role": "tool", "tool_call_id": "call_1", "content": "def a(): return 1"},
                {"role": "user", "content": "Continue."},
            ],
            "optional_tools": [{
                "type": "function",
                "function": {"name": "read_file", "description": "Read", "parameters": {"type": "object", "properties": {}}},
            }],
            "tool_result_is_error": True,
        }
        body = integration_mock.dev_messages_body(case)
        self.assertEqual(body["model"], "step-router")
        self.assertEqual(body["messages"][0], {"role": "user", "content": "Explain the short function below."})
        self.assertEqual(body["messages"][1]["role"], "assistant")
        tool_use = body["messages"][1]["content"][0]
        self.assertEqual(tool_use, {"type": "tool_use", "id": "call_1", "name": "read_file", "input": {"path": "a.py"}})
        tool_result = body["messages"][2]["content"][0]
        self.assertEqual(tool_result["type"], "tool_result")
        self.assertEqual(tool_result["tool_use_id"], "call_1")
        self.assertTrue(tool_result["is_error"])
        self.assertEqual(body["messages"][2]["content"][1], {"type": "text", "text": "Continue."})
        self.assertEqual(len(body["messages"]), 3)
        self.assertEqual(body["tools"], [{
            "name": "read_file", "description": "Read",
            "input_schema": {"type": "object", "properties": {}},
        }])

    def test_messages_conversion_merges_parallel_tool_results(self):
        case = {
            "case_id": "parallel",
            "requested_model": "step-router",
            "messages": [
                {"role": "user", "content": "Explain."},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}},
                    {"id": "call_2", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"b.py"}'}},
                ]},
                {"role": "tool", "tool_call_id": "call_1", "content": "a"},
                {"role": "tool", "tool_call_id": "call_2", "content": "b"},
            ],
        }
        body = integration_mock.dev_messages_body(case)
        self.assertEqual(len(body["messages"]), 3)
        results = body["messages"][2]["content"]
        self.assertEqual([block["tool_use_id"] for block in results], ["call_1", "call_2"])
        self.assertEqual([block["content"] for block in results], ["a", "b"])

    def test_messages_conversion_preserves_assistant_text_with_tool_calls(self):
        case = {
            "case_id": "assistant-text",
            "requested_model": "step-router",
            "messages": [
                {"role": "user", "content": "Read the note."},
                {"role": "assistant", "content": "I will read the note first.", "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path":"note.txt"}'},
                }]},
                {"role": "tool", "tool_call_id": "call_1", "content": "note body"},
            ],
        }
        body = integration_mock.dev_messages_body(case)
        self.assertEqual(body["messages"][1]["role"], "assistant")
        self.assertEqual(body["messages"][1]["content"], [
            {"type": "text", "text": "I will read the note first."},
            {"type": "tool_use", "id": "call_1", "name": "read_file", "input": {"path": "note.txt"}},
        ])

    def test_messages_conversion_merges_consecutive_user_text_as_separate_blocks(self):
        case = {
            "case_id": "consecutive-user",
            "requested_model": "step-router",
            "messages": [
                {"role": "user", "content": "第一行\n第二行"},
                {"role": "user", "content": "  spaced  "},
            ],
        }
        body = integration_mock.dev_messages_body(case)
        self.assertEqual(body["messages"], [{
            "role": "user",
            "content": [
                {"type": "text", "text": "第一行\n第二行"},
                {"type": "text", "text": "  spaced  "},
            ],
        }])

    def test_messages_conversion_rejects_empty_user_turn(self):
        case = {
            "case_id": "empty",
            "requested_model": "step-router",
            "messages": [{"role": "user", "content": ""}],
        }
        with self.assertRaisesRegex(AssertionError, "empty user turn"):
            integration_mock.dev_messages_body(case)

    def test_messages_conversion_merges_consecutive_user_turns(self):
        case = {
            "case_id": "retry",
            "requested_model": "step-router",
            "messages": [
                {"role": "user", "content": "Explain the short function below."},
                {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
                }]},
                {"role": "tool", "tool_call_id": "call_1", "content": "Error: timeout"},
                {"role": "user", "content": "请重试"},
            ],
        }
        body = integration_mock.dev_messages_body(case)
        self.assertEqual([message["role"] for message in body["messages"]], ["user", "assistant", "user"])
        last_blocks = body["messages"][2]["content"]
        self.assertEqual(last_blocks[0]["type"], "tool_result")
        self.assertEqual(last_blocks[1], {"type": "text", "text": "请重试"})

    def test_messages_conversion_rejects_invalid_tool_history(self):
        base = {
            "case_id": "invalid",
            "requested_model": "step-router",
            "messages": [
                {"role": "user", "content": "Explain."},
                {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
                }]},
                {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
            ],
        }
        mutations = {
            "unknown_tool_result_id": lambda c: c["messages"][2].update(tool_call_id="other"),
            "duplicate_tool_call_id": lambda c: c["messages"][1]["tool_calls"].append(copy.deepcopy(c["messages"][1]["tool_calls"][0])),
            "unanswered_tool_call": lambda c: c["messages"].pop(),
            "result_without_call": lambda c: c.update(messages=[{"role": "user", "content": "hi"}, {"role": "tool", "tool_call_id": "call_1", "content": "ok"}]),
            "non_object_arguments": lambda c: c["messages"][1]["tool_calls"][0]["function"].update(arguments="[1, 2]"),
            "invalid_json_arguments": lambda c: c["messages"][1]["tool_calls"][0]["function"].update(arguments="{"),
            "empty_tool_content": lambda c: c["messages"][2].update(content=""),
            "missing_tool_name": lambda c: c["messages"][1]["tool_calls"][0]["function"].pop("name"),
            "assistant_empty": lambda c: c.update(messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": None}]),
            "bad_tool_result_is_error_type": lambda c: c.update(tool_result_is_error="false"),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                case = copy.deepcopy(base)
                mutate(case)
                with self.assertRaises(AssertionError):
                    integration_mock.dev_messages_body(case)

    def test_messages_conversion_rejects_invalid_optional_tools(self):
        base = {
            "case_id": "tools",
            "requested_model": "step-router",
            "messages": [{"role": "user", "content": "hi"}],
            "optional_tools": [{
                "type": "function",
                "function": {"name": "read_file", "description": "Read", "parameters": {"type": "object"}},
            }],
        }
        mutations = {
            "missing_parameters": lambda c: c["optional_tools"][0]["function"].pop("parameters"),
            "non_object_parameters": lambda c: c["optional_tools"][0]["function"].update(parameters=[]),
            "empty_name": lambda c: c["optional_tools"][0]["function"].update(name=""),
            "non_string_description": lambda c: c["optional_tools"][0]["function"].update(description=42),
            "empty_tools": lambda c: c.update(optional_tools=[]),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                case = copy.deepcopy(base)
                mutate(case)
                with self.assertRaises(AssertionError):
                    integration_mock.dev_messages_body(case)

    def test_dev_cases_for_protocol_skips_openai_only_cases(self):
        cases = [
            {"case_id": "both"},
            {"case_id": "openai-only", "protocols": ["openai"]},
        ]
        self.assertEqual(
            [case["case_id"] for case in integration_mock.dev_cases_for_protocol(cases, "openai")],
            ["both", "openai-only"],
        )
        self.assertEqual(
            [case["case_id"] for case in integration_mock.dev_cases_for_protocol(cases, "messages")],
            ["both"],
        )

    def test_assert_messages_transit_accepts_matching_history(self):
        expected = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "call_1", "name": "read_file", "input": {"path": "a"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "ok", "is_error": True}]},
        ]
        record = {"messages": json.loads(json.dumps(expected))}
        integration_mock.assert_messages_transit(record, expected, "test")

    def test_assert_messages_transit_accepts_text_block_equivalence_both_directions(self):
        record = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
        integration_mock.assert_messages_transit(record, [{"role": "user", "content": "hi"}], "test")
        record = {"messages": [{"role": "user", "content": "hi"}]}
        integration_mock.assert_messages_transit(
            record, [{"role": "user", "content": [{"type": "text", "text": "hi"}]}], "test",
        )
        record["messages"][0]["content"] = "changed"
        with self.assertRaisesRegex(AssertionError, "text changed"):
            integration_mock.assert_messages_transit(
                record, [{"role": "user", "content": [{"type": "text", "text": "hi"}]}], "test",
            )

    def test_assert_messages_transit_preserves_exact_text_content(self):
        text = "  第一行\n第二行\n\ndiff --git a/app.py b/app.py\n-old = 1\n+new = 2  "
        expected = [{"role": "user", "content": text}]
        for got_text in (
            text,
            [{"type": "text", "text": text}],
        ):
            with self.subTest(form="string" if isinstance(got_text, str) else "block"):
                integration_mock.assert_messages_transit(
                    {"messages": [{"role": "user", "content": got_text}]}, expected, "test",
                )
        for changed in (
            text.strip(),
            text + " ",
            text.replace("\n", "\r\n"),
            text.replace("第二行", "第二行!"),
            text[:-1],
            text + "\nextra",
            text.replace("第一行", "第一行 "),
        ):
            with self.subTest(changed=changed[-20:]):
                with self.assertRaisesRegex(AssertionError, "text changed"):
                    integration_mock.assert_messages_transit(
                        {"messages": [{"role": "user", "content": changed}]}, expected, "test",
                    )

    def test_assert_messages_transit_rejects_role_order_and_count_changes(self):
        expected = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        cases = {
            "length": expected + [{"role": "user", "content": "extra"}],
            "role": [expected[0], {"role": "user", "content": "hello"}],
            "order": [expected[1], expected[0]],
        }
        for name, messages in cases.items():
            with self.subTest(name=name):
                with self.assertRaises(AssertionError):
                    integration_mock.assert_messages_transit({"messages": messages}, expected, "test")
        with self.assertRaisesRegex(AssertionError, "unexpected message fields"):
            integration_mock.assert_messages_transit(
                {"messages": [{"role": "user", "content": "hi", "extra": True}, expected[1]]}, expected, "test",
            )

    def test_assert_messages_transit_rejects_invalid_text_blocks_and_unknown_blocks(self):
        expected = [{"role": "user", "content": "hello"}]
        invalid_contents = [
            [],
            [{"type": "text"}],
            [{"type": "text", "text": None}],
            [{"type": "text", "text": 123}],
            [{"type": "text", "text": "hello", "extra": True}],
            [{"type": "text", "text": "hello"}, {"type": "text", "text": "hello"}],
            [{"type": "image", "source": {}}],
            [{"type": "text", "text": "hello"}, {"type": "unknown"}],
            None,
            42,
        ]
        for content in invalid_contents:
            with self.subTest(content=content):
                with self.assertRaises(AssertionError):
                    integration_mock.assert_messages_transit(
                        {"messages": [{"role": "user", "content": content}]}, expected, "test",
                    )

    def test_assert_messages_transit_handles_multiple_text_blocks_strictly(self):
        expected = [{"role": "user", "content": [
            {"type": "text", "text": "first"},
            {"type": "text", "text": "second"},
        ]}]
        integration_mock.assert_messages_transit(
            {"messages": [{"role": "user", "content": [
                {"type": "text", "text": "first"},
                {"type": "text", "text": "second"},
            ]}]}, expected, "test",
        )
        for got in (
            "firstsecond",
            [{"type": "text", "text": "firstsecond"}],
            [{"type": "text", "text": "second"}, {"type": "text", "text": "first"}],
            [{"type": "text", "text": "first"}],
            [{"type": "text", "text": "first"}, {"type": "text", "text": "second"}, {"type": "text", "text": "third"}],
        ):
            with self.subTest(got=got):
                with self.assertRaises(AssertionError):
                    integration_mock.assert_messages_transit(
                        {"messages": [{"role": "user", "content": got}]}, expected, "test",
                    )

    def test_assert_messages_transit_validates_tool_blocks_strictly(self):
        expected = [
            {"role": "assistant", "content": [
                {"type": "text", "text": "reading"},
                {"type": "tool_use", "id": "call_1", "name": "read_file", "input": {"path": "a.py"}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_1", "content": "ok", "is_error": True},
                {"type": "text", "text": "继续"},
            ]},
        ]
        router_shape = [
            {"role": "assistant", "content": [
                {"type": "text", "text": "reading"},
                {"type": "tool_use", "id": "call_1", "name": "read_file", "input": {"path": "a.py"}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_1", "content": [{"type": "text", "text": "ok"}], "is_error": True},
                {"type": "text", "text": "继续"},
            ]},
        ]
        integration_mock.assert_messages_transit({"messages": router_shape}, expected, "test")
        mutations = {
            "tool_use_id": lambda m: m[0]["content"][1].update(id="other"),
            "tool_name": lambda m: m[0]["content"][1].update(name="other"),
            "tool_input": lambda m: m[0]["content"][1]["input"].update(path="b.py"),
            "tool_input_type": lambda m: m[0]["content"][1].update(input="{}"),
            "tool_result_id": lambda m: m[1]["content"][0].update(tool_use_id="other"),
            "tool_result_content": lambda m: m[1]["content"][0].update(content=[{"type": "text", "text": "changed"}]),
            "tool_result_content_type": lambda m: m[1]["content"][0].update(content=42),
            "tool_result_extra_block": lambda m: m[1]["content"][0].update(content=[{"type": "text", "text": "ok"}, {"type": "image"}]),
            "tool_result_missing_field": lambda m: m[1]["content"][0].pop("content"),
            "tool_result_unknown_field": lambda m: m[1]["content"][0].update(extra=True),
            "tool_use_missing_text": lambda m: m[0]["content"].pop(0),
            "block_order": lambda m: m[1]["content"].reverse(),
            "is_error_removed": lambda m: m[1]["content"][0].pop("is_error"),
            "is_error_false": lambda m: m[1]["content"][0].update(is_error=False),
            "is_error_string": lambda m: m[1]["content"][0].update(is_error="true"),
            "is_error_int": lambda m: m[1]["content"][0].update(is_error=1),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                messages = json.loads(json.dumps(router_shape))
                mutate(messages)
                with self.assertRaises(AssertionError):
                    integration_mock.assert_messages_transit({"messages": messages}, expected, "test")

    def test_assert_messages_transit_is_error_default_semantics(self):
        expected = [{"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call_1", "content": "ok"},
        ]}]
        for got in (
            {"type": "tool_result", "tool_use_id": "call_1", "content": "ok"},
            {"type": "tool_result", "tool_use_id": "call_1", "content": "ok", "is_error": False},
        ):
            integration_mock.assert_messages_transit(
                {"messages": [{"role": "user", "content": [got]}]}, expected, "test",
            )
        for value in (True, "false", 0, 1):
            with self.subTest(value=value):
                with self.assertRaises(AssertionError):
                    integration_mock.assert_messages_transit(
                        {"messages": [{"role": "user", "content": [
                            {"type": "tool_result", "tool_use_id": "call_1", "content": "ok", "is_error": value},
                        ]}]}, expected, "test",
                    )

    def router_split_messages(self, body: dict) -> list[dict]:
        return router_split_messages(body)

    def test_evaluate_messages_transit_accepts_strict_and_split_shapes(self):
        cases = integration_mock.load_dev_cases()
        body41 = integration_mock.dev_messages_body(cases[40])
        strict_actual = self.router_split_messages(body41)
        strict_result = integration_mock.evaluate_messages_transit(
            {"messages": strict_actual}, body41["messages"], "tool-loop-read-success",
        )
        self.assertEqual(strict_result["status"], "strict_shape_equal")
        self.assertTrue(strict_result["strict_shape_equal"])
        self.assertFalse(strict_result["equivalent_after_tool_result_split"])
        self.assertEqual(strict_result["expected_message_count"], 3)
        self.assertEqual(strict_result["actual_message_count"], 3)
        self.assertEqual(strict_result["split_messages"], [])
        self.assertIsNone(strict_result["first_mismatch"])
        expected_specs = {
            44: (4, 2, 0, ["call_1", "call_2"]),
            45: (4, 1, 1, ["call_1"]),
            88: (5, 2, 1, ["call_1", "call_2"]),
        }
        for index, (actual_count, tr_count, text_count, ids) in expected_specs.items():
            case = cases[index - 1]
            body = integration_mock.dev_messages_body(case)
            actual = self.router_split_messages(body)
            with self.subTest(case=case["case_id"]):
                self.assertEqual(len(actual), actual_count)
                result = integration_mock.evaluate_messages_transit(
                    {"messages": actual}, body["messages"], case["case_id"],
                )
                self.assertEqual(result["status"], "equivalent_after_tool_result_split")
                self.assertFalse(result["strict_shape_equal"])
                self.assertTrue(result["equivalent_after_tool_result_split"])
                self.assertEqual(result["expected_message_count"], len(body["messages"]))
                self.assertEqual(result["actual_message_count"], actual_count)
                self.assertEqual(result["expected_roles"], [m["role"] for m in body["messages"]])
                self.assertEqual(result["actual_roles"], [m["role"] for m in actual])
                self.assertEqual(len(result["split_messages"]), 1)
                split = result["split_messages"][0]
                self.assertEqual(split["expected_index"], 2)
                self.assertEqual(split["tool_result_messages"], tr_count)
                self.assertEqual(split["trailing_text_messages"], text_count)
                self.assertEqual(split["tool_result_ids"], ids)
                self.assertEqual(len(split["actual_indices"]), tr_count + text_count)
                self.assertIsNotNone(result["strict_difference"])
                self.assertIsNone(result["first_mismatch"])
                self.assertEqual(result["expected_summary"]["count"], len(body["messages"]))
                self.assertEqual(result["actual_summary"]["count"], actual_count)
                integration_mock.assert_messages_transit({"messages": actual}, body["messages"], case["case_id"])

    def test_evaluate_messages_transit_split_negative_mutations(self):
        cases = integration_mock.load_dev_cases()
        case = cases[87]
        body = integration_mock.dev_messages_body(case)
        expected = body["messages"]
        base_actual = self.router_split_messages(body)
        mutations = {
            "drop_tool_result": lambda m: m.pop(3),
            "drop_trailing_text": lambda m: m.pop(),
            "duplicate_tool_result": lambda m: m.insert(3, copy.deepcopy(m[2])),
            "swap_tool_results": lambda m: (m.__setitem__(2, copy.deepcopy(base_actual[3])), m.__setitem__(3, copy.deepcopy(base_actual[2]))),
            "change_tool_use_id": lambda m: m[2]["content"][0].update(tool_use_id="call_x"),
            "empty_tool_use_id": lambda m: m[2]["content"][0].update(tool_use_id=""),
            "non_string_tool_use_id": lambda m: m[2]["content"][0].update(tool_use_id=1),
            "change_tool_result_text": lambda m: m[2]["content"][0]["content"][0].update(text="changed"),
            "truncate_tool_result_text": lambda m: m[2]["content"][0]["content"][0].update(text="def a(): return "),
            "empty_tool_result_text": lambda m: m[2]["content"][0]["content"][0].update(text=""),
            "add_is_error_true": lambda m: m[2]["content"][0].update(is_error=True),
            "is_error_string": lambda m: m[2]["content"][0].update(is_error="true"),
            "extra_tool_result_field": lambda m: m[2]["content"][0].update(extra=True),
            "missing_tool_result_content": lambda m: m[2]["content"][0].pop("content"),
            "tool_result_extra_block": lambda m: m[2]["content"][0]["content"].append({"type": "text", "text": "extra"}),
            "tool_result_unknown_block": lambda m: m[2]["content"][0]["content"].append({"type": "image"}),
            "two_blocks_in_tool_result_message": lambda m: m[2]["content"].append(copy.deepcopy(m[2]["content"][0])),
            "change_trailing_text": lambda m: m[4]["content"][0].update(text="changed"),
            "truncate_trailing_text": lambda m: m[4]["content"][0].update(text="总结"),
            "empty_trailing_text": lambda m: m[4]["content"][0].update(text=""),
            "duplicate_trailing_text": lambda m: m.append(copy.deepcopy(m[4])),
            "trailing_text_wrong_role": lambda m: m[4].update(role="assistant"),
            "trailing_text_unknown_block": lambda m: m[4]["content"].append({"type": "image"}),
            "split_message_extra_field": lambda m: m[2].update(extra=True),
            "split_message_missing_content": lambda m: m[2].pop("content"),
            "assistant_text_dropped": lambda m: m[1]["content"].pop(0),
            "assistant_text_changed": lambda m: m[1]["content"][0].update(text="changed"),
            "assistant_tool_use_dropped": lambda m: m[1]["content"].pop(1),
            "assistant_tool_name_changed": lambda m: m[1]["content"][1].update(name="lookup"),
            "assistant_tool_input_changed": lambda m: m[1]["content"][1]["input"].update(path="b.py"),
            "assistant_tool_id_changed": lambda m: m[1]["content"][1].update(id="call_x"),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                actual = copy.deepcopy(base_actual)
                mutate(actual)
                result = integration_mock.evaluate_messages_transit(
                    {"messages": actual}, expected, case["case_id"],
                )
                self.assertEqual(result["status"], "semantic_mismatch", msg=name)
                self.assertFalse(result["strict_shape_equal"])
                self.assertFalse(result["equivalent_after_tool_result_split"])
                self.assertIsNotNone(result["first_mismatch"])
                self.assertTrue(result["first_mismatch"]["message"])
                with self.assertRaises(AssertionError):
                    integration_mock.assert_messages_transit({"messages": actual}, expected, case["case_id"])

    def test_evaluate_messages_transit_split_boundary_negatives(self):
        expected = [
            {"role": "user", "content": "read"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "call_1", "name": "read_file", "input": {"path": "a"}},
                {"type": "tool_use", "id": "call_2", "name": "read_file", "input": {"path": "b"}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_1", "content": "one", "is_error": True},
                {"type": "tool_result", "tool_use_id": "call_2", "content": "two"},
                {"type": "text", "text": "next"},
            ]},
        ]
        valid_split = [
            {"role": "user", "content": [{"type": "text", "text": "read"}]},
            {"role": "assistant", "content": copy.deepcopy(expected[1]["content"])},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": [{"type": "text", "text": "one"}], "is_error": True}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_2", "content": [{"type": "text", "text": "two"}]}]},
            {"role": "user", "content": [{"type": "text", "text": "next"}]},
        ]
        result = integration_mock.evaluate_messages_transit(
            {"messages": valid_split}, expected, "test",
        )
        self.assertEqual(result["status"], "equivalent_after_tool_result_split")
        self.assertEqual(result["split_messages"][0]["tool_result_ids"], ["call_1", "call_2"])
        self.assertEqual(result["split_messages"][0]["trailing_text_messages"], 1)
        negatives = {
            "merged_trailing_text": valid_split[:3] + [
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "call_2", "content": [{"type": "text", "text": "two"}]},
                    {"type": "text", "text": "next"},
                ]},
            ],
            "cross_turn_merge": valid_split[:2] + [
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "call_1", "content": [{"type": "text", "text": "one"}], "is_error": True},
                    {"type": "tool_result", "tool_use_id": "call_2", "content": [{"type": "text", "text": "two"}]},
                ]},
                {"role": "user", "content": [{"type": "text", "text": "next"}]},
            ],
            "is_error_dropped": [
                valid_split[0], valid_split[1],
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": [{"type": "text", "text": "one"}]}]},
                valid_split[3], valid_split[4],
            ],
            "trailing_text_before_tool_result": valid_split[:2] + [
                {"role": "user", "content": [{"type": "text", "text": "next"}]},
                valid_split[2], valid_split[3],
            ],
        }
        for name, messages in negatives.items():
            with self.subTest(name=name):
                result = integration_mock.evaluate_messages_transit(
                    {"messages": messages}, expected, "test",
                )
                self.assertEqual(result["status"], "semantic_mismatch")
        merged_tool_results = valid_split[:2] + [
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_1", "content": [{"type": "text", "text": "one"}], "is_error": True},
                {"type": "tool_result", "tool_use_id": "call_2", "content": [{"type": "text", "text": "two"}]},
                {"type": "text", "text": "next"},
            ]},
        ]
        result = integration_mock.evaluate_messages_transit(
            {"messages": merged_tool_results}, expected, "test",
        )
        self.assertEqual(result["status"], "strict_shape_equal")
        no_preceding = [{"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call_1", "content": "one"},
        ]}]
        result = integration_mock.evaluate_messages_transit(
            {"messages": no_preceding}, no_preceding, "test",
        )
        self.assertEqual(result["status"], "strict_shape_equal")
        wrong_expected = [
            {"role": "user", "content": "read"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "call_9", "name": "read_file", "input": {"path": "a"}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_1", "content": "one"},
                {"type": "tool_result", "tool_use_id": "call_2", "content": "two"},
            ]},
        ]
        result = integration_mock.evaluate_messages_transit(
            {"messages": [
                wrong_expected[0],
                wrong_expected[1],
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": [{"type": "text", "text": "one"}]}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_2", "content": [{"type": "text", "text": "two"}]}]},
            ]},
            wrong_expected,
            "test",
        )
        self.assertEqual(result["status"], "semantic_mismatch")
        self.assertIn("preceding assistant", result["first_mismatch"]["message"])
        trailing_string_split = [
            {"role": "user", "content": [{"type": "text", "text": "read"}]},
            {"role": "assistant", "content": copy.deepcopy(expected[1]["content"])},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": [{"type": "text", "text": "one"}], "is_error": True}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_2", "content": [{"type": "text", "text": "two"}], "is_error": False}]},
            {"role": "user", "content": "next"},
        ]
        result = integration_mock.evaluate_messages_transit(
            {"messages": trailing_string_split}, expected, "test",
        )
        self.assertEqual(result["status"], "equivalent_after_tool_result_split")
        adjacent_expected = [
            {"role": "user", "content": "a"},
            {"role": "user", "content": "b"},
        ]
        result = integration_mock.evaluate_messages_transit(
            {"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]},
            adjacent_expected,
            "test",
        )
        self.assertEqual(result["status"], "semantic_mismatch")

    def test_summarize_messages_evidence_is_redacted_and_hashed(self):
        messages = [
            {"role": "user", "content": "secret prompt text"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "assistant secret"},
                {"type": "tool_use", "id": "call_1", "name": "read_file", "input": {"path": "secret/path.txt"}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_1", "content": "secret tool output", "is_error": True},
                {"type": "text", "text": "secret trailing"},
            ]},
        ]
        summary = integration_mock.summarize_messages(messages)
        serialized = json.dumps(summary, ensure_ascii=False)
        self.assertEqual(summary["count"], 3)
        self.assertEqual(summary["roles"], ["user", "assistant", "user"])
        self.assertFalse(summary["truncated"])
        for secret in ("secret prompt text", "assistant secret", "secret/path.txt", "secret tool output", "secret trailing"):
            self.assertNotIn(secret, serialized)
        self.assertEqual(summary["messages"][0]["content"]["length"], len("secret prompt text"))
        self.assertEqual(len(summary["messages"][0]["content"]["sha256"]), 64)
        blocks = summary["messages"][1]["content"]["blocks"]
        self.assertEqual(blocks[0]["type"], "text")
        self.assertEqual(blocks[0]["text_length"], len("assistant secret"))
        self.assertEqual(blocks[1]["type"], "tool_use")
        self.assertEqual(blocks[1]["id"], "call_1")
        self.assertEqual(blocks[1]["name"], "read_file")
        self.assertEqual(blocks[1]["input"]["keys"], ["path"])
        self.assertEqual(blocks[1]["input"]["field_types"], {"path": "str"})
        self.assertEqual(len(blocks[1]["input"]["sha256"]), 64)
        tool_result = summary["messages"][2]["content"]["blocks"][0]
        self.assertEqual(tool_result["tool_use_id"], "call_1")
        self.assertEqual(tool_result["is_error"], {"present": True, "type": "bool", "value": True})
        self.assertEqual(tool_result["content"]["normalized_texts_sha256"], integration_mock._sha256_canonical(["secret tool output"]))
        string_vs_block = [
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_1", "content": "secret tool output"},
            ]},
        ]
        block_vs_string = [
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_1", "content": [{"type": "text", "text": "secret tool output"}]},
            ]},
        ]
        self.assertEqual(
            integration_mock.summarize_messages(string_vs_block)["messages"][0]["content"]["blocks"][0]["content"]["normalized_texts_sha256"],
            integration_mock.summarize_messages(block_vs_string)["messages"][0]["content"]["blocks"][0]["content"]["normalized_texts_sha256"],
        )
        truncated = integration_mock.summarize_messages(messages, limit=2)
        self.assertTrue(truncated["truncated"])
        self.assertEqual(len(truncated["messages"]), 2)

    def test_tool_choice_transit_validation_matrix(self):
        tools = [{
            "name": "read_file", "description": "Read",
            "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
        }]
        base = {"model": "step-router", "messages": [{"role": "user", "content": "hi"}], "tools": tools}
        valid_pairs = [
            ({}, {}),
            ({}, {"type": "auto"}),
            ({"tool_choice": "auto"}, {"type": "auto"}),
            ({"tool_choice": {"type": "auto"}}, {"type": "auto"}),
            ({"tool_choice": "none"}, {"type": "none"}),
            ({"tool_choice": {"type": "none"}}, {"type": "none"}),
            ({"tool_choice": "any"}, {"type": "any"}),
            ({"tool_choice": "required"}, {"type": "required"}),
            ({"tool_choice": {"type": "any"}}, {"type": "required"}),
            ({"tool_choice": {"type": "tool", "name": "read_file"}}, {"type": "tool", "name": "read_file"}),
        ]
        for client_choice, upstream_choice in valid_pairs:
            with self.subTest(valid=(client_choice, upstream_choice)):
                client_body = {**base, **client_choice}
                upstream_body = dict(base)
                if upstream_choice:
                    upstream_body["tool_choice"] = upstream_choice
                result = integration_mock.validate_tool_choice_transit(client_body, upstream_body, "test")
                self.assertIn("client", result)
                self.assertIn("upstream", result)
                self.assertEqual(
                    result["router_materialized"],
                    not client_choice and bool(upstream_choice),
                )
        no_tools = {"model": "step-router", "messages": [{"role": "user", "content": "hi"}]}
        result = integration_mock.validate_tool_choice_transit(no_tools, no_tools, "test")
        self.assertEqual(result["upstream"]["semantic"], "absent")
        invalid_pairs = [
            ({}, {"type": "none"}),
            ({}, {"type": "any"}),
            ({}, {"type": "required"}),
            ({}, {"type": "tool", "name": "read_file"}),
            ({"tool_choice": "auto"}, {}),
            ({"tool_choice": "auto"}, {"type": "none"}),
            ({"tool_choice": "none"}, {"type": "auto"}),
            ({"tool_choice": "none"}, {}),
            ({"tool_choice": {"type": "tool", "name": "read_file"}}, {"type": "tool", "name": "other"}),
            ({"tool_choice": {"type": "tool", "name": "undeclared"}}, {"type": "tool", "name": "undeclared"}),
            ({"tool_choice": {"type": "tool", "name": "read_file"}}, {"type": "auto"}),
            ({"tool_choice": {"type": "auto"}}, {"type": "auto", "extra": True}),
        ]
        for client_choice, upstream_choice in invalid_pairs:
            with self.subTest(invalid=(client_choice, upstream_choice)):
                client_body = {**base, **client_choice}
                upstream_body = dict(base)
                if upstream_choice:
                    upstream_body["tool_choice"] = upstream_choice
                with self.assertRaises(AssertionError):
                    integration_mock.validate_tool_choice_transit(client_body, upstream_body, "test")
        invalid_values = [None, "", "unknown", 42, [], {}, {"type": ""}, {"type": "bogus"}, {"type": "auto", "name": "x"}, {"type": "tool"}, {"type": "tool", "name": ""}, {"type": "tool", "name": "read_file", "extra": 1}]
        for value in invalid_values:
            with self.subTest(invalid_value=value):
                with self.assertRaises(AssertionError):
                    integration_mock.normalize_tool_choice({"tool_choice": value}, "test")
        with self.assertRaises(AssertionError):
            integration_mock.validate_tool_choice_transit(no_tools, {**no_tools, "tool_choice": "auto"}, "test")

    def test_assert_messages_tools_transit_is_strict(self):
        body = {"tools": [{
            "name": "read_file", "description": "Read a file",
            "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
        }]}
        record = {"tools": json.loads(json.dumps(body["tools"]))}
        integration_mock.assert_messages_tools_transit(record, body, "test")
        integration_mock.assert_messages_tools_transit({"tools": None}, {"messages": []}, "test")
        mutations = {
            "name": lambda t: t[0].update(name="other"),
            "description": lambda t: t[0].update(description="changed"),
            "schema": lambda t: t[0]["input_schema"]["properties"]["path"].update(type="integer"),
            "missing_schema": lambda t: t[0].pop("input_schema"),
            "extra_field": lambda t: t[0].update(extra=True),
            "extra_tool": lambda t: t.append(copy.deepcopy(t[0])),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                tools = json.loads(json.dumps(body["tools"]))
                mutate(tools)
                with self.assertRaises(AssertionError):
                    integration_mock.assert_messages_tools_transit({"tools": tools}, body, "test")
        with self.assertRaisesRegex(AssertionError, "unexpected tools"):
            integration_mock.assert_messages_tools_transit({"tools": body["tools"]}, {"messages": []}, "test")
        no_description = {"tools": [{"name": "read_file", "input_schema": {"type": "object"}}]}
        integration_mock.assert_messages_tools_transit(
            no_description,
            {"tools": [{"name": "read_file", "description": "", "input_schema": {"type": "object"}}]},
            "test",
        )

    def test_fixture_expectations_cover_both_policies(self):
        cases = integration_mock.load_dev_cases()
        messages_cases = integration_mock.dev_cases_for_protocol(cases, "messages")
        self.assertEqual(len(messages_cases), len(cases))
        self.assertEqual(len(cases), 100)
        for policy in ("baseline", "lightweight-dev"):
            rows = [integration_mock.policy_expectation(case, policy) for case in cases]
            self.assertTrue(all(row["logical_model"] in {"step5", "step37-flash"} for row in rows))


class IntegrationDevCaseRunnerTests(unittest.TestCase):
    USAGE = {
        "prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28,
        "prompt_tokens_details": {"cached_tokens": 12},
        "completion_tokens_details": {"reasoning_tokens": 3},
    }
    MESSAGES_TEXT = "def merge_sorted_lists(a, b):\n    return sorted(a + b)"
    TOOL_TEXT = "mock tool result received"
    TOOL_INPUT = {"path": "mock/note.txt"}
    _UNSET = object()

    def fixture_case(self, case_id: str) -> dict:
        return next(case for case in load_cases() + load_r1_cases() if case["case_id"] == case_id)

    def openai_record(self, case: dict, body: dict, model: str) -> dict:
        return {
            "path": "/step_plan/v1/chat/completions",
            "model": model,
            "authorization_present": True,
            "authorization_sha256": authorization_fingerprint("Bearer validation-only"),
            "messages": integration_mock.case_messages(case),
            "tools": body.get("tools"),
            "body": {**body, "model": model},
        }

    def test_openai_dev_case_accepts_candidate_flash_route(self):
        case = self.fixture_case("dev-commit-zh")
        body = integration_mock.dev_request_body(case)
        record = self.openai_record(case, body, "mock-flash")
        response = {
            "id": "chatcmpl-test", "object": "chat.completion", "created": 1, "model": "mock-flash",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": self.USAGE,
        }
        headers = {
            "content-type": "application/json",
            "x-vsr-selected-model": "step37-flash",
            "x-vsr-selected-decision": "flash-dev-light",
            "x-vsr-response-path": "upstream",
        }
        with patch.object(integration_mock, "post_chat", return_value=(200, headers, json.dumps(response))), patch.object(
            integration_mock, "read_records", side_effect=[[], [record]],
        ):
            row = integration_mock.run_dev_case(1, case, "lightweight-dev", Path("unused"))
        self.assertEqual(row["case_id"], "dev-commit-zh")
        self.assertEqual(row["profile"], "openai")
        self.assertEqual(row["policy"], "lightweight-dev")
        self.assertEqual(row["selected_model"], "step37-flash")
        self.assertEqual(row["decision"], "flash-dev-light")
        self.assertEqual(row["provider_model"], "mock-flash")
        self.assertEqual(row["finish_reason"], "stop")
        self.assertEqual(row["mock_requests_delta"], 1)
        self.assertEqual(row["status"], "PASS")
        self.assertTrue(row["auth_ok"] and row["transit_ok"] and row["tools_transit_ok"])

    def test_openai_dev_case_rejects_unexpected_decision(self):
        case = self.fixture_case("dev-commit-zh")
        body = integration_mock.dev_request_body(case)
        record = self.openai_record(case, body, "mock-step-5")
        response = {
            "id": "chatcmpl-test", "object": "chat.completion", "created": 1, "model": "mock-step-5",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": self.USAGE,
        }
        headers = {
            "content-type": "application/json",
            "x-vsr-selected-model": "step5",
            "x-vsr-selected-decision": "step5-default",
            "x-vsr-response-path": "upstream",
        }
        with patch.object(integration_mock, "post_chat", return_value=(200, headers, json.dumps(response))), patch.object(
            integration_mock, "read_records", side_effect=[[], [record]],
        ):
            with self.assertRaisesRegex(AssertionError, "selected model"):
                integration_mock.run_dev_case(1, case, "lightweight-dev", Path("unused"))

    def openai_dev_response(
        self, model: str, body: dict, *, message: dict | None = None, finish_reason: str = "stop",
    ) -> dict:
        if message is None:
            response = build_mock_response(body, model)
            return response
        return {
            "id": "chatcmpl-test", "object": "chat.completion", "created": 1, "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": self.USAGE,
        }

    def openai_dev_headers(self, model: str, decision: str) -> dict:
        return {
            "content-type": "application/json",
            "x-vsr-selected-model": model,
            "x-vsr-selected-decision": decision,
            "x-vsr-response-path": "upstream",
        }

    def run_openai_dev_case(self, case: dict, record: dict, response: dict, headers: dict) -> dict:
        with patch.object(
            integration_mock, "post_chat", return_value=(200, headers, json.dumps(response)),
        ), patch.object(integration_mock, "read_records", side_effect=[[], [record]]):
            return integration_mock.run_dev_case(1, case, "lightweight-dev", Path("unused"))

    def test_openai_dev_case_tools_declared_read_file_uses_valid_path(self):
        case = self.fixture_case("tools-declared-dev-light")
        body = integration_mock.dev_request_body(case)
        record = self.openai_record(case, body, "mock-flash")
        response = self.openai_dev_response("mock-flash", record["body"])
        row = self.run_openai_dev_case(
            case, record, response, self.openai_dev_headers("step37-flash", "flash-dev-light"),
        )
        self.assertEqual(row["status"], "PASS")
        self.assertEqual(row["selected_model"], "step37-flash")
        self.assertEqual(row["finish_reason"], "tool_calls")
        self.assertEqual(row["response_kind"], "tool_calls")

    def test_openai_dev_case_rejects_read_file_term_misuse(self):
        case = self.fixture_case("tools-declared-dev-light")
        body = integration_mock.dev_request_body(case)
        record = self.openai_record(case, body, "mock-flash")
        bad_calls = [{
            "id": "call_mock_1", "type": "function",
            "function": {"name": "read_file", "arguments": '{"term":"mock"}'},
        }]
        response = self.openai_dev_response(
            "mock-flash", record["body"],
            message={"role": "assistant", "content": None, "tool_calls": bad_calls},
            finish_reason="tool_calls",
        )
        with self.assertRaisesRegex(AssertionError, "missing required field"):
            self.run_openai_dev_case(
                case, record, response, self.openai_dev_headers("step37-flash", "flash-dev-light"),
            )

    def test_openai_dev_case_rejects_bad_tool_arguments_and_undeclared_names(self):
        case = self.fixture_case("tools-declared-dev-light")
        body = integration_mock.dev_request_body(case)
        record = self.openai_record(case, body, "mock-flash")
        scenarios = (
            ("missing_path", "read_file", "{}", "missing required field"),
            ("path_number", "read_file", '{"path": 123}', "type mismatch"),
            ("path_null", "read_file", '{"path": null}', "type mismatch"),
            ("path_array", "read_file", '{"path": []}', "type mismatch"),
            ("not_object", "read_file", "[]", "JSON object"),
            ("undeclared", "other", '{"path":"mock/note.txt"}', "undeclared tool"),
        )
        for name, tool_name, arguments, pattern in scenarios:
            with self.subTest(name=name):
                bad_calls = [{
                    "id": "call_mock_1", "type": "function",
                    "function": {"name": tool_name, "arguments": arguments},
                }]
                response = self.openai_dev_response(
                    "mock-flash", record["body"],
                    message={"role": "assistant", "content": None, "tool_calls": bad_calls},
                    finish_reason="tool_calls",
                )
                with self.assertRaisesRegex(AssertionError, pattern):
                    self.run_openai_dev_case(
                        case, record, response, self.openai_dev_headers("step37-flash", "flash-dev-light"),
                    )

    def test_openai_dev_case_rejects_tool_calls_without_declared_tools(self):
        case = self.fixture_case("dev-commit-zh")
        body = integration_mock.dev_request_body(case)
        record = self.openai_record(case, body, "mock-flash")
        bad_calls = [{
            "id": "call_mock_1", "type": "function",
            "function": {"name": "read_file", "arguments": '{"path":"mock/note.txt"}'},
        }]
        response = self.openai_dev_response(
            "mock-flash", record["body"],
            message={"role": "assistant", "content": None, "tool_calls": bad_calls},
            finish_reason="tool_calls",
        )
        with self.assertRaisesRegex(AssertionError, "without declared tools"):
            self.run_openai_dev_case(
                case, record, response, self.openai_dev_headers("step37-flash", "flash-dev-light"),
            )

    def test_openai_dev_case_rejects_injected_tools_when_client_declared_none(self):
        case = self.fixture_case("dev-commit-zh")
        body = integration_mock.dev_request_body(case)
        record = self.openai_record(case, body, "mock-flash")
        record["tools"] = [{
            "type": "function",
            "function": {
                "name": "read_file", "description": "Read a file",
                "parameters": {
                    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"],
                },
            },
        }]
        response = self.openai_dev_response("mock-flash", record["body"])
        with self.assertRaisesRegex(AssertionError, "tools changed in transit"):
            self.run_openai_dev_case(
                case, record, response, self.openai_dev_headers("step37-flash", "flash-dev-light"),
            )

    def test_openai_dev_case_tool_history_keeps_text_terminal(self):
        case = self.fixture_case("tool-loop-read-error")
        body = integration_mock.dev_request_body(case)
        record = self.openai_record(case, body, "mock-step-5")
        response = self.openai_dev_response("mock-step-5", record["body"])
        self.assertEqual(response["choices"][0]["finish_reason"], "stop")
        row = self.run_openai_dev_case(
            case, record, response, self.openai_dev_headers("step5", "step5-tool-loop"),
        )
        self.assertEqual(row["status"], "PASS")
        self.assertEqual(row["response_kind"], "text")
        tool_calls = [{
            "id": "call_mock_1", "type": "function",
            "function": {"name": "read_file", "arguments": '{"path":"mock/note.txt"}'},
        }]
        bad_response = self.openai_dev_response(
            "mock-step-5", record["body"],
            message={"role": "assistant", "content": None, "tool_calls": tool_calls},
            finish_reason="tool_calls",
        )
        with self.assertRaisesRegex(AssertionError, "expected text terminal"):
            self.run_openai_dev_case(
                case, record, bad_response, self.openai_dev_headers("step5", "step5-tool-loop"),
            )

    def test_normalized_dev_messages_does_not_drop_empty_user_message(self):
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "user", "content": ""},
        ]
        self.assertEqual(
            integration_mock.normalized_dev_messages(messages),
            [{"role": "user", "content": "hello"}, {"role": "user", "content": ""}],
        )

    def router_messages(self, body: dict) -> list[dict]:
        messages = []
        for message in body["messages"]:
            role = message.get("role")
            content = message.get("content")
            if isinstance(content, str):
                messages.append({"role": role, "content": [{"type": "text", "text": content}]})
            elif isinstance(content, list):
                blocks = []
                for block in content:
                    if block.get("type") == "tool_result":
                        new_block = {
                            "type": "tool_result",
                            "tool_use_id": block["tool_use_id"],
                            "content": [{"type": "text", "text": block["content"]}],
                        }
                        if "is_error" in block:
                            new_block["is_error"] = block["is_error"]
                        blocks.append(new_block)
                    else:
                        blocks.append(copy.deepcopy(block))
                messages.append({"role": role, "content": blocks})
        return messages

    def messages_record(
        self, case: dict, body: dict, model: str, *, messages: list | None = None,
        upstream_tool_choice: object = _UNSET, body_model: str | None = None,
        record_overrides: dict | None = None,
    ) -> dict:
        record_body = copy.deepcopy(body)
        record_body["model"] = body_model if body_model is not None else model
        if upstream_tool_choice is not self._UNSET:
            record_body["tool_choice"] = upstream_tool_choice
        record = {
            "path": "/step_plan/v1/messages",
            "model": model,
            "x_api_key_present": True,
            "x_api_key_sha256": authorization_fingerprint("validation-only"),
            "authorization_present": False,
            "authorization_sha256": "",
            "messages": copy.deepcopy(messages if messages is not None else record_body["messages"]),
            "tools": copy.deepcopy(record_body.get("tools")),
            "body": record_body,
        }
        if record_overrides:
            record.update(record_overrides)
        return record

    def messages_response(self, model: str, text: str | None = None, **overrides) -> dict:
        payload = {
            "id": "msg-test", "type": "message", "role": "assistant", "model": model,
            "content": [{"type": "text", "text": text if text is not None else self.MESSAGES_TEXT}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 20, "output_tokens": 8},
        }
        payload.update(overrides)
        return payload

    def messages_tool_response(
        self, model: str, *, tool_id: str = "call_mock_1", name: str = "read_file",
        tool_input: object = _UNSET, **overrides,
    ) -> dict:
        payload = {
            "id": "msg-test", "type": "message", "role": "assistant", "model": model,
            "content": [{
                "type": "tool_use", "id": tool_id, "name": name,
                "input": copy.deepcopy(self.TOOL_INPUT) if tool_input is self._UNSET else tool_input,
            }],
            "stop_reason": "tool_use", "stop_sequence": None,
            "usage": {"input_tokens": 20, "output_tokens": 8},
        }
        payload.update(overrides)
        return payload

    def messages_headers(self, model: str = "step37-flash", decision: str = "flash-dev-light") -> dict:
        return {
            "content-type": "application/json",
            "x-vsr-selected-model": model,
            "x-vsr-selected-decision": decision,
            "x-vsr-response-path": "upstream",
        }

    def run_messages_case(
        self, case: dict, record: dict | None, payload: dict | None, headers: dict, *,
        policy: str = "lightweight-dev", raw: str | None = None,
        records_side_effect: list | None = None, trace: dict | None = None,
    ) -> dict:
        body = json.dumps(payload) if raw is None else raw
        side_effect = records_side_effect if records_side_effect is not None else [[], [record]]
        with patch.object(
            integration_mock, "post_messages", return_value=(200, headers, body),
        ), patch.object(integration_mock, "read_records", side_effect=side_effect):
            return integration_mock.run_dev_case_messages(
                1, case, policy, Path("unused"), trace=trace, case_index=0,
            )

    def run_messages_case_failure(
        self, case: dict, record: dict | None, payload: dict | None, headers: dict, *,
        policy: str = "lightweight-dev", raw: str | None = None,
        records_side_effect: list | None = None, pattern: str | None = None,
    ) -> tuple[AssertionError, dict]:
        trace: dict = {}
        with self.assertRaises(AssertionError) as raised:
            self.run_messages_case(
                case, record, payload, headers, policy=policy, raw=raw,
                records_side_effect=records_side_effect, trace=trace,
            )
        if pattern is not None:
            self.assertRegex(str(raised.exception), pattern)
        return raised.exception, trace["evidence"]

    def test_messages_dev_case_accepts_candidate_flash_route(self):
        case = self.fixture_case("dev-commit-zh")
        body = integration_mock.dev_messages_body(case)
        record = self.messages_record(case, body, "mock-flash")
        headers = self.messages_headers()
        row = self.run_messages_case(case, record, self.messages_response("mock-flash"), headers)
        self.assertEqual(row["case_id"], "dev-commit-zh")
        self.assertEqual(row["profile"], "messages")
        self.assertEqual(row["policy"], "lightweight-dev")
        self.assertEqual(row["selected_model"], "step37-flash")
        self.assertEqual(row["decision"], "flash-dev-light")
        self.assertEqual(row["provider_model"], "mock-flash")
        self.assertEqual(row["stop_reason"], "end_turn")
        self.assertEqual(row["content_types"], ["text"])
        self.assertEqual(row["mock_requests_delta"], 1)
        self.assertEqual(row["status"], "PASS")
        self.assertEqual(row["response_kind"], "text")
        self.assertFalse(row["request_has_tools"])
        self.assertFalse(row["mock_tool_use"])
        self.assertFalse(row["router_materialized_tool_choice"])
        self.assertTrue(row["auth_ok"] and row["transit_ok"] and row["tools_transit_ok"] and row["usage_ok"])
        evidence = row["evidence"]
        self.assertEqual(evidence["mock_requests_before"], 0)
        self.assertEqual(evidence["mock_requests_after"], 1)
        self.assertEqual(evidence["mock_requests_delta"], 1)
        self.assertEqual(evidence["upstream"]["record_index"], 0)
        self.assertEqual(evidence["expected_terminal_from_upstream"]["kind"], "text")
        self.assertTrue(all(item["status"] == "passed" for name, item in evidence["checks"].items()
                            if name != "tool_use_contract"))

    def test_messages_dev_case_accepts_real_router_text_block_shape(self):
        case = self.fixture_case("dev-commit-zh")
        body = integration_mock.dev_messages_body(case)
        record = self.messages_record(case, body, "mock-flash", messages=self.router_messages(body))
        headers = self.messages_headers()
        row = self.run_messages_case(case, record, self.messages_response("mock-flash"), headers)
        self.assertEqual(row["decision"], "flash-dev-light")
        self.assertTrue(row["transit_ok"])

    def test_messages_dev_case_accepts_router_split_tool_history(self):
        for case_id, expected_actual_count in (
            ("tool-loop-parallel", 4),
            ("tool-loop-retry", 4),
            ("r1-multi-tool-then-user-text", 5),
        ):
            with self.subTest(case=case_id):
                case = self.fixture_case(case_id)
                body = integration_mock.dev_messages_body(case)
                actual_messages = router_split_messages(body)
                self.assertEqual(len(actual_messages), expected_actual_count)
                upstream_body = copy.deepcopy(body)
                upstream_body["model"] = "mock-step-5"
                upstream_body["messages"] = copy.deepcopy(actual_messages)
                upstream_body["tool_choice"] = {"type": "auto"}
                response = build_messages_response(upstream_body)
                record = self.messages_record(
                    case, body, "mock-step-5", messages=actual_messages,
                    upstream_tool_choice={"type": "auto"},
                )
                record["body"]["messages"] = copy.deepcopy(actual_messages)
                headers = self.messages_headers("step5", "step5-tool-loop")
                row = self.run_messages_case(case, record, response, headers, policy="baseline")
                self.assertEqual(row["status"], "PASS")
                self.assertEqual(row["messages_transit_status"], "equivalent_after_tool_result_split")
                self.assertFalse(row["strict_shape_equal"])
                self.assertTrue(row["equivalent_after_tool_result_split"])
                self.assertEqual(row["expected_message_count"], len(body["messages"]))
                self.assertEqual(row["actual_message_count"], expected_actual_count)
                self.assertTrue(row["tool_result_split"])
                self.assertEqual(row["tool_result_split"][0]["expected_index"], 2)
                self.assertTrue(row["transit_ok"])
                self.assertTrue(row["tools_transit_ok"])
                self.assertTrue(row["tool_choice_transit_ok"])
                self.assertTrue(row["auth_ok"])
                self.assertEqual(row["client_messages"]["count"], len(body["messages"]))
                self.assertEqual(row["upstream_messages"]["count"], expected_actual_count)
                evidence = row["evidence"]
                self.assertEqual(
                    evidence["checks"]["messages_transit"],
                    {"status": "passed", "detail": "equivalent_after_tool_result_split"},
                )
                self.assertEqual(
                    evidence["checks"]["tool_choice_transit"]["status"], "passed",
                )
                self.assertTrue(evidence["messages_transit"]["strict_difference"])
                self.assertIsNone(evidence["messages_transit"]["first_mismatch"])
                self.assertEqual(
                    evidence["messages_transit"]["expected_summary"]["count"], len(body["messages"]),
                )
                self.assertEqual(
                    evidence["messages_transit"]["actual_summary"]["count"], expected_actual_count,
                )

    def test_messages_dev_case_rejects_tool_choice_none_with_valid_text_response(self):
        case = self.fixture_case("tools-declared-dev-light")
        body = integration_mock.dev_messages_body(case)
        upstream_body = copy.deepcopy(body)
        upstream_body["model"] = "mock-flash"
        upstream_body["tool_choice"] = {"type": "none"}
        response = build_messages_response(upstream_body)
        self.assertEqual(response["stop_reason"], "end_turn")
        record = self.messages_record(
            case, body, "mock-flash", messages=self.router_messages(body),
            upstream_tool_choice={"type": "none"},
        )
        headers = self.messages_headers()
        error, evidence = self.run_messages_case_failure(
            case, record, response, headers, pattern="tool_choice",
        )
        self.assertIn("router changed default tool_choice to none", str(error))
        self.assertEqual(evidence["checks"]["tool_choice_transit"]["status"], "failed")
        self.assertEqual(evidence["checks"]["response_terminal"]["status"], "passed")
        self.assertEqual(evidence["checks"]["messages_transit"]["status"], "passed")
        self.assertEqual(evidence["checks"]["tools_transit"]["status"], "passed")
        self.assertEqual(evidence["tool_choice_transit"]["status"], "failed")
        self.assertIn("router changed default tool_choice", evidence["tool_choice_transit"]["error"])
        self.assertIn("tool_choice", evidence["errors"][0])
        for name in ("messages_transit", "response_terminal", "tools_transit", "tool_choice_transit"):
            self.assertIn(name, evidence["checks"])

    def test_messages_dev_case_rejects_unexpected_tool_choice_without_tools(self):
        case = self.fixture_case("dev-commit-zh")
        body = integration_mock.dev_messages_body(case)
        record = self.messages_record(
            case, body, "mock-flash", upstream_tool_choice={"type": "auto"},
        )
        headers = self.messages_headers()
        error, evidence = self.run_messages_case_failure(
            case, record, self.messages_response("mock-flash"), headers,
            pattern="unexpected tool_choice auto without declared tools",
        )
        self.assertEqual(evidence["checks"]["tool_choice_transit"]["status"], "failed")
        self.assertEqual(evidence["checks"]["response_terminal"]["status"], "passed")

    def test_messages_dev_case_preserves_explicit_client_tool_choice_none(self):
        case = self.fixture_case("tools-declared-dev-light")
        body = integration_mock.dev_messages_body(case)
        body["tool_choice"] = {"type": "none"}
        upstream_body = copy.deepcopy(body)
        upstream_body["model"] = "mock-flash"
        response = build_messages_response(upstream_body)
        record = self.messages_record(
            case, body, "mock-flash", messages=self.router_messages(body),
            upstream_tool_choice={"type": "none"},
        )
        headers = self.messages_headers()
        with patch.object(integration_mock, "dev_messages_body", return_value=body):
            row = self.run_messages_case(case, record, response, headers)
        self.assertEqual(row["status"], "PASS")
        self.assertTrue(row["tool_choice_transit_ok"])
        self.assertEqual(row["response_kind"], "text")
        self.assertFalse(row["router_materialized_tool_choice"])
        self.assertEqual(row["client_tool_choice"], {"present": True, "type": "dict", "semantic": "none"})

    def test_messages_dev_case_http_exception_preserves_unique_mock_request_evidence(self):
        case = self.fixture_case("dev-commit-zh")
        body = integration_mock.dev_messages_body(case)
        record = self.messages_record(case, body, "mock-flash")
        headers = self.messages_headers()
        trace: dict = {}
        with patch.object(
            integration_mock, "post_messages", side_effect=OSError("connection reset"),
        ), patch.object(integration_mock, "read_records", side_effect=[[], [record]]):
            with self.assertRaisesRegex(AssertionError, "HTTP request failed"):
                integration_mock.run_dev_case_messages(
                    1, case, "lightweight-dev", Path("unused"), trace=trace, case_index=0,
                )
        evidence = trace["evidence"]
        self.assertEqual(evidence["client_error"], "OSError: connection reset")
        self.assertEqual(evidence["checks"]["http_status"]["status"], "failed")
        self.assertEqual(evidence["checks"]["mock_request_count"]["status"], "passed")
        self.assertTrue(evidence["upstream"]["available"])
        self.assertTrue(evidence["upstream"]["http_response_unavailable"])
        self.assertEqual(evidence["upstream"]["record_index"], 0)
        request = evidence["upstream"]["request"]
        self.assertEqual(request["path"], "/step_plan/v1/messages")
        self.assertEqual(request["model"], "mock-flash")
        self.assertEqual(request["body_model"], "mock-flash")
        self.assertEqual(request["messages"]["count"], len(body["messages"]))
        self.assertEqual(evidence["checks"]["messages_transit"]["status"], "not_run")
        self.assertEqual(evidence["checks"]["tool_choice_transit"]["status"], "not_run")
        self.assertEqual(evidence["errors"][0], "dev-commit-zh: HTTP request failed: OSError: connection reset")
        for records_after, reason, count_status in (
            ([], "http_request_failed_no_new_request", "failed"),
            ([record, record], "http_request_failed_duplicate_or_unexpected_requests", "failed"),
        ):
            with self.subTest(reason=reason):
                trace = {}
                with patch.object(
                    integration_mock, "post_messages", side_effect=OSError("connection reset"),
                ), patch.object(integration_mock, "read_records", side_effect=[[], records_after]):
                    with self.assertRaisesRegex(AssertionError, "HTTP request failed"):
                        integration_mock.run_dev_case_messages(
                            1, case, "lightweight-dev", Path("unused"), trace=trace, case_index=0,
                        )
                evidence = trace["evidence"]
                self.assertFalse(evidence["upstream"]["available"])
                self.assertEqual(evidence["upstream"]["reason"], reason)
                self.assertEqual(evidence["checks"]["mock_request_count"]["status"], count_status)
                self.assertEqual(evidence["errors"][0], "dev-commit-zh: HTTP request failed: OSError: connection reset")

    def test_run_dev_matrix_ledger_uses_actual_upstream_fields(self):
        case = self.fixture_case("dev-commit-zh")
        row = {
            "case_id": case["case_id"],
            "status": "PASS",
            "provider_model": "mock-flash",
            "mock_path": "/step_plan/v1/messages",
            "mock_requests_delta": 1,
            "evidence": {
                "mock_requests_delta": 1,
                "mock_requests_after": 1,
                "upstream": {
                    "available": True,
                    "request": {
                        "path": "/step_plan/v1/messages",
                        "model": "mock-flash",
                        "body_model": "mock-flash",
                        "x_api_key_present": False,
                        "x_api_key_fingerprint_match": False,
                        "authorization_present": False,
                        "authorization_fingerprint_match": False,
                    },
                },
            },
        }
        progress: dict = {}
        ledger: list[dict] = []
        with patch.object(integration_mock, "load_dev_cases", return_value=[case]), patch.object(
            integration_mock, "read_records", return_value=[],
        ), patch.object(integration_mock, "run_dev_case_messages", return_value=row):
            result = integration_mock.run_dev_matrix(
                1, Path("unused"), "lightweight-dev", "messages", progress=progress, ledger=ledger,
            )
        self.assertEqual(result["cases"], 1)
        entry = ledger[0]
        self.assertEqual(entry["status"], "PASS")
        self.assertEqual(entry["provider_model"], "mock-flash")
        self.assertEqual(entry["body_model"], "mock-flash")
        self.assertEqual(entry["path"], "/step_plan/v1/messages")
        self.assertIs(entry["x_api_key_present"], False)
        self.assertIs(entry["x_api_key_fingerprint_match"], False)
        self.assertIs(entry["authorization_present"], False)
        self.assertIs(entry["authorization_fingerprint_match"], False)
        self.assertIs(entry["upstream_available"], True)

    def test_messages_dev_case_accepts_tool_use_terminal_for_declared_tools(self):
        case = self.fixture_case("b2-read-config-zh")
        body = integration_mock.dev_messages_body(case)
        record = self.messages_record(
            case, body, "mock-step-5", messages=self.router_messages(body),
            upstream_tool_choice={"type": "auto"},
        )
        headers = self.messages_headers("step5", "step5-default")
        row = self.run_messages_case(
            case, record, self.messages_tool_response("mock-step-5"), headers, policy="baseline",
        )
        self.assertEqual(row["decision"], "step5-default")
        self.assertEqual(row["stop_reason"], "tool_use")
        self.assertEqual(row["response_kind"], "tool_use")
        self.assertEqual(row["content_types"], ["tool_use"])
        self.assertEqual(row["status"], "PASS")
        self.assertTrue(row["request_has_tools"])
        self.assertTrue(row["mock_tool_use"])
        self.assertEqual(row["upstream_tool_choice"], {"present": True, "type": "dict", "semantic": "auto"})
        self.assertTrue(row["router_materialized_tool_choice"])
        self.assertEqual(row["tool_use"]["id"], "call_mock_1")
        self.assertEqual(row["tool_use"]["name"], "read_file")
        self.assertEqual(row["tool_use"]["input"], {
            "type": "dict", "keys": ["path"], "field_types": {"path": "str"},
        })
        evidence = row["evidence"]
        self.assertEqual(evidence["expected_terminal_from_upstream"]["kind"], "tool_use")
        self.assertEqual(evidence["expected_terminal_from_upstream"]["tool_input_keys"], ["path"])
        self.assertEqual(evidence["checks"]["tool_use_contract"]["status"], "passed")

    def test_messages_dev_case_tool_contract_for_read_file_cases_with_real_mock_builder(self):
        scenarios = [
            ("b2-read-config-zh", "baseline", "step5", "step5-default", "mock-step-5"),
            ("b2-read-config-zh", "lightweight-dev", "step5", "step5-default", "mock-step-5"),
            ("b2-read-readme-en", "baseline", "step5", "step5-default", "mock-step-5"),
            ("b2-read-readme-en", "lightweight-dev", "step5", "step5-default", "mock-step-5"),
            ("tools-declared-dev-light", "baseline", "step5", "step5-default", "mock-step-5"),
            ("tools-declared-dev-light", "lightweight-dev", "step37-flash", "flash-dev-light", "mock-flash"),
        ]
        for case_id, policy, logical, decision, provider in scenarios:
            with self.subTest(case=case_id, policy=policy):
                case = self.fixture_case(case_id)
                body = integration_mock.dev_messages_body(case)
                upstream_body = copy.deepcopy(body)
                upstream_body["model"] = provider
                upstream_body["tool_choice"] = {"type": "auto"}
                response = build_messages_response(upstream_body)
                record = self.messages_record(
                    case, body, provider, messages=self.router_messages(body),
                    upstream_tool_choice={"type": "auto"},
                )
                headers = self.messages_headers(logical, decision)
                row = self.run_messages_case(case, record, response, headers, policy=policy)
                self.assertEqual(row["status"], "PASS")
                self.assertEqual(row["selected_model"], logical)
                self.assertEqual(row["decision"], decision)
                self.assertEqual(row["provider_model"], provider)
                self.assertEqual(row["response_kind"], "tool_use")
                self.assertEqual(row["tool_use"]["name"], "read_file")
                self.assertEqual(row["tool_use"]["input"]["keys"], ["path"])
                self.assertEqual(row["tool_use"]["input"]["field_types"], {"path": "str"})
                self.assertEqual(response["content"][0]["input"], self.TOOL_INPUT)

    def test_messages_dev_case_tool_terminal_follows_upstream_tool_choice(self):
        case = self.fixture_case("tools-declared-dev-light")
        body = integration_mock.dev_messages_body(case)
        headers = self.messages_headers()
        for upstream_choice, expected_kind, expected_stop in (
            (self._UNSET, "text", "end_turn"),
            ({"type": "auto"}, "tool_use", "tool_use"),
        ):
            with self.subTest(upstream_choice=upstream_choice):
                upstream_body = copy.deepcopy(body)
                upstream_body["model"] = "mock-flash"
                if upstream_choice is not self._UNSET:
                    upstream_body["tool_choice"] = upstream_choice
                response = build_messages_response(upstream_body)
                record = self.messages_record(
                    case, body, "mock-flash", messages=self.router_messages(body),
                    upstream_tool_choice=upstream_choice,
                )
                row = self.run_messages_case(case, record, response, headers)
                self.assertEqual(row["response_kind"], expected_kind)
                self.assertEqual(row["stop_reason"], expected_stop)
                self.assertEqual(row["mock_tool_use"], expected_kind == "tool_use")
                self.assertEqual(row["upstream_tool_choice"]["present"], upstream_choice is not self._UNSET)
                self.assertEqual(
                    row["router_materialized_tool_choice"], upstream_choice is not self._UNSET,
                )

    def test_messages_dev_case_rejects_text_terminal_when_tool_use_expected(self):
        case = self.fixture_case("tools-declared-dev-light")
        body = integration_mock.dev_messages_body(case)
        record = self.messages_record(
            case, body, "mock-flash", messages=self.router_messages(body),
            upstream_tool_choice={"type": "auto"},
        )
        headers = self.messages_headers()
        error, evidence = self.run_messages_case_failure(
            case, record, self.messages_response("mock-flash"), headers, pattern="expected tool_use",
        )
        self.assertIn("terminal mismatch", str(error))
        self.assertEqual(evidence["checks"]["response_terminal"]["status"], "failed")
        self.assertEqual(evidence["checks"]["response_model"]["status"], "passed")

    def test_messages_dev_case_rejects_tool_use_terminal_when_text_expected(self):
        case = self.fixture_case("dev-commit-zh")
        body = integration_mock.dev_messages_body(case)
        record = self.messages_record(case, body, "mock-flash")
        headers = self.messages_headers()
        self.run_messages_case_failure(
            case, record, self.messages_tool_response("mock-flash"), headers, pattern="expected end_turn",
        )

    def test_messages_dev_case_rejects_invalid_tool_use_response(self):
        case = self.fixture_case("tools-declared-dev-light")
        body = integration_mock.dev_messages_body(case)
        record = self.messages_record(
            case, body, "mock-flash", messages=self.router_messages(body),
            upstream_tool_choice={"type": "auto"},
        )
        headers = self.messages_headers()
        missing_input = self.messages_tool_response("mock-flash")
        missing_input["content"][0].pop("input")
        invalid_responses = {
            "wrong_id": (self.messages_tool_response("mock-flash", tool_id="other"), "tool_use id mismatch"),
            "missing_id": (self.messages_tool_response("mock-flash", tool_id=""), "tool_use id mismatch"),
            "wrong_name": (self.messages_tool_response("mock-flash", name="other"), "tool_use name mismatch"),
            "missing_name": (self.messages_tool_response("mock-flash", name=""), "tool_use name mismatch"),
            "input_string": (self.messages_tool_response("mock-flash", tool_input="{}"), "input must be an object"),
            "input_term": (self.messages_tool_response("mock-flash", tool_input={"term": "mock"}), "missing required field"),
            "input_empty": (self.messages_tool_response("mock-flash", tool_input={}), "missing required field"),
            "input_missing": (missing_input, "tool_use fields mismatch"),
            "input_null": (self.messages_tool_response("mock-flash", tool_input=None), "input must be an object"),
            "input_number": (self.messages_tool_response("mock-flash", tool_input=42), "input must be an object"),
            "path_number": (self.messages_tool_response("mock-flash", tool_input={"path": 123}), "type mismatch"),
            "path_boolean": (self.messages_tool_response("mock-flash", tool_input={"path": True}), "type mismatch"),
            "path_array": (self.messages_tool_response("mock-flash", tool_input={"path": []}), "type mismatch"),
            "path_null": (self.messages_tool_response("mock-flash", tool_input={"path": None}), "type mismatch"),
            "path_wrong_value": (self.messages_tool_response("mock-flash", tool_input={"path": "other.txt"}), "does not match mock contract"),
            "extra_param": (self.messages_tool_response("mock-flash", tool_input={"path": "mock/note.txt", "extra": 1}), "unexpected field"),
            "extra_block": (self.messages_tool_response("mock-flash", content=[
                {"type": "tool_use", "id": "call_mock_1", "name": "read_file", "input": {"path": "mock/note.txt"}},
                {"type": "text", "text": "extra"},
            ]), "exactly one tool_use block"),
            "missing_usage": (
                {k: v for k, v in self.messages_tool_response("mock-flash").items() if k != "usage"},
                "usage mismatch",
            ),
            "wrong_model": (self.messages_tool_response("mock-step-5"), "response model mismatch"),
            "empty_content": (self.messages_tool_response("mock-flash", content=[]), "no content blocks"),
        }
        for name, (payload, pattern) in invalid_responses.items():
            with self.subTest(name=name):
                error, evidence = self.run_messages_case_failure(
                    case, record, payload, headers, pattern=pattern,
                )
                failed_checks = [
                    check_name for check_name, item in evidence["checks"].items()
                    if item["status"] == "failed"
                ]
                self.assertTrue(failed_checks, f"{name} did not record a failed check")
                self.assertEqual(evidence["upstream"]["available"], True)

    def test_messages_dev_case_preserves_tool_error_history(self):
        case = self.fixture_case("tool-loop-read-error")
        body = integration_mock.dev_messages_body(case)
        record = self.messages_record(
            case, body, "mock-step-5", messages=self.router_messages(body),
        )
        headers = self.messages_headers("step5", "step5-tool-loop")
        row = self.run_messages_case(
            case, record, self.messages_response("mock-step-5", self.TOOL_TEXT), headers, policy="baseline",
        )
        self.assertEqual(row["decision"], "step5-tool-loop")
        self.assertTrue(row["transit_ok"])
        self.assertTrue(row["request_has_tools"])
        self.assertEqual(row["response_kind"], "text")
        self.assertFalse(row["mock_tool_use"])
        self.assertEqual(row["stop_reason"], "end_turn")
        self.assertTrue(record["messages"][-1]["content"][0]["is_error"])

    def test_messages_dev_case_rejects_dropped_or_retyped_tool_error_flag(self):
        case = self.fixture_case("tool-loop-read-error")
        body = integration_mock.dev_messages_body(case)
        headers = self.messages_headers("step5", "step5-tool-loop")
        for mutation, pattern in (
            (lambda block: block.pop("is_error"), "is_error"),
            (lambda block: block.update(is_error="false"), "is_error"),
            (lambda block: block.update(is_error=0), "is_error"),
        ):
            with self.subTest(pattern=pattern):
                router_messages = self.router_messages(body)
                mutation(router_messages[-1]["content"][0])
                record = self.messages_record(
                    case, body, "mock-step-5", messages=router_messages,
                )
                error, evidence = self.run_messages_case_failure(
                    case, record, self.messages_response("mock-step-5", self.TOOL_TEXT),
                    headers, policy="baseline", pattern=pattern,
                )
                self.assertEqual(evidence["checks"]["messages_transit"]["status"], "failed")

    def test_messages_dev_case_rejects_tool_schema_or_history_change(self):
        case = self.fixture_case("tools-declared-dev-light")
        body = integration_mock.dev_messages_body(case)
        headers = self.messages_headers()
        tool_response = self.messages_tool_response("mock-flash", name="read_file")
        for mutate, pattern, check_name in (
            (lambda r: r["tools"][0].update(name="other"), "name changed", "tools_transit"),
            (
                lambda r: r["tools"][0]["input_schema"]["properties"]["path"].update(type="integer"),
                "input_schema", "tools_transit",
            ),
            (
                lambda r: r["messages"][0]["content"][0].update(
                    text=r["messages"][0]["content"][0]["text"] + "!",
                ),
                "text changed", "messages_transit",
            ),
        ):
            with self.subTest(pattern=pattern):
                record = self.messages_record(
                    case, body, "mock-flash", messages=self.router_messages(body),
                    upstream_tool_choice={"type": "auto"},
                )
                mutate(record)
                error, evidence = self.run_messages_case_failure(
                    case, record, tool_response, headers, pattern=pattern,
                )
                self.assertEqual(evidence["checks"][check_name]["status"], "failed")

    def test_messages_dev_case_rejects_backend_and_auth_mismatches(self):
        case = self.fixture_case("dev-commit-zh")
        body = integration_mock.dev_messages_body(case)
        headers = self.messages_headers()
        cases = [
            ("path", {"path": "/step_plan/v1/chat/completions"}, "unexpected Messages backend path"),
            ("model", {"model": "mock-step-5"}, "mock provider model mismatch"),
            ("x_api_key_missing", {"x_api_key_present": False}, "x-api-key missing"),
            ("x_api_key_fingerprint", {"x_api_key_sha256": "wrong"}, "x-api-key fingerprint mismatch"),
        ]
        for name, overrides, pattern in cases:
            with self.subTest(name=name):
                record = self.messages_record(case, body, "mock-flash", record_overrides=overrides)
                error, evidence = self.run_messages_case_failure(
                    case, record, self.messages_response("mock-flash"), headers, pattern=pattern,
                )
                self.assertEqual(evidence["upstream"]["available"], True)
        with self.subTest(name="body_model"):
            record = self.messages_record(case, body, "mock-flash", body_model="mock-step-5")
            error, evidence = self.run_messages_case_failure(
                case, record, self.messages_response("mock-flash"), headers,
                pattern="mock body model mismatch",
            )
            self.assertEqual(evidence["checks"]["mock_provider_model"]["status"], "passed")
            self.assertEqual(evidence["checks"]["mock_body_model"]["status"], "failed")
        with self.subTest(name="x_api_key_statuses"):
            record = self.messages_record(
                case, body, "mock-flash", record_overrides={"x_api_key_sha256": "wrong"},
            )
            error, evidence = self.run_messages_case_failure(
                case, record, self.messages_response("mock-flash"), headers, pattern="x-api-key fingerprint",
            )
            self.assertEqual(evidence["checks"]["mock_x_api_key_present"]["status"], "passed")
            self.assertEqual(evidence["checks"]["mock_x_api_key_fingerprint"]["status"], "failed")

    def test_messages_dev_case_rejects_wrong_mock_request_count(self):
        case = self.fixture_case("dev-commit-zh")
        body = integration_mock.dev_messages_body(case)
        record = self.messages_record(case, body, "mock-flash")
        headers = self.messages_headers()
        for records_after, expected_delta, reason in (
            ([], 0, "no_new_request"),
            ([record, record], 2, "duplicate_or_unexpected_requests"),
        ):
            with self.subTest(delta=expected_delta):
                error, evidence = self.run_messages_case_failure(
                    case, record, self.messages_response("mock-flash"), headers,
                    records_side_effect=[[], records_after],
                    pattern="expected one mock request",
                )
                self.assertEqual(evidence["mock_requests_delta"], expected_delta)
                self.assertFalse(evidence["upstream"]["available"])
                self.assertEqual(evidence["upstream"]["reason"], reason)
                self.assertEqual(evidence["checks"]["response_model"]["status"], "passed")
                self.assertNotEqual(evidence["checks"]["mock_path"]["status"], "passed")

    def test_messages_dev_case_zero_new_requests_never_uses_previous_record(self):
        case = self.fixture_case("b2-read-config-zh")
        body = integration_mock.dev_messages_body(case)
        previous = self.messages_record(case, body, "mock-flash")
        headers = self.messages_headers("step5", "step5-default")
        error, evidence = self.run_messages_case_failure(
            case, previous, self.messages_response("mock-step-5", self.MESSAGES_TEXT), headers,
            policy="baseline", records_side_effect=[[previous], [previous]],
            pattern="expected one mock request, got 0",
        )
        self.assertEqual(evidence["mock_requests_before"], 1)
        self.assertEqual(evidence["mock_requests_after"], 1)
        self.assertEqual(evidence["mock_requests_delta"], 0)
        self.assertFalse(evidence["upstream"]["available"])
        self.assertEqual(evidence["upstream"]["reason"], "no_new_request")
        self.assertNotIn("record_index", evidence["upstream"])
        self.assertNotIn("mock-flash", json.dumps(evidence["upstream"]))
        self.assertEqual(evidence["checks"]["response_terminal"]["status"], "insufficient_evidence")
        self.assertNotEqual(evidence["checks"]["mock_path"]["status"], "passed")

    def test_messages_dev_case_two_new_requests_rejected_even_if_second_is_correct(self):
        case = self.fixture_case("b2-read-config-zh")
        body = integration_mock.dev_messages_body(case)
        correct = self.messages_record(
            case, body, "mock-step-5", messages=self.router_messages(body),
            upstream_tool_choice={"type": "auto"},
        )
        wrong = self.messages_record(case, body, "mock-flash")
        headers = self.messages_headers("step5", "step5-default")
        error, evidence = self.run_messages_case_failure(
            case, correct, self.messages_tool_response("mock-step-5"), headers,
            policy="baseline", records_side_effect=[[], [wrong, correct]],
            pattern="expected one mock request, got 2",
        )
        self.assertEqual(evidence["mock_requests_delta"], 2)
        self.assertFalse(evidence["upstream"]["available"])
        self.assertEqual(evidence["upstream"]["reason"], "duplicate_or_unexpected_requests")
        self.assertEqual(len(evidence["upstream"]["new_request_summaries"]), 2)
        self.assertNotEqual(evidence["checks"]["mock_path"]["status"], "passed")

    def test_messages_dev_case_evidence_preserved_when_response_and_collection_fail(self):
        case = self.fixture_case("dev-commit-zh")
        body = integration_mock.dev_messages_body(case)
        record = self.messages_record(case, body, "mock-flash")
        headers = self.messages_headers()
        with self.subTest(name="response_model_mismatch_keeps_record"):
            error, evidence = self.run_messages_case_failure(
                case, record, self.messages_response("mock-step-5"), headers,
                pattern="response model mismatch",
            )
            self.assertTrue(evidence["upstream"]["available"])
            self.assertEqual(evidence["upstream"]["record_index"], 0)
            self.assertEqual(evidence["checks"]["response_model"]["status"], "failed")
            self.assertEqual(evidence["checks"]["mock_provider_model"]["status"], "passed")
            self.assertEqual(evidence["checks"]["messages_transit"]["status"], "passed")
            self.assertEqual(evidence["checks"]["tools_transit"]["status"], "passed")
        with self.subTest(name="corrupt_log_does_not_override_response_error"):
            error, evidence = self.run_messages_case_failure(
                case, record, self.messages_response("mock-step-5"), headers,
                records_side_effect=[[], json.JSONDecodeError("bad", "doc", 0)],
                pattern="response model mismatch",
            )
            self.assertIn("mock_log_error_after", evidence)
            self.assertFalse(evidence["upstream"]["available"])
            self.assertEqual(evidence["upstream"]["reason"], "mock_log_unreadable")
            self.assertEqual(evidence["checks"]["response_model"]["status"], "failed")
            self.assertNotIn("record_index", evidence["upstream"])
        with self.subTest(name="log_shortened"):
            error, evidence = self.run_messages_case_failure(
                case, record, self.messages_response("mock-flash"), headers,
                records_side_effect=[[record, record], [record]],
                pattern="mock request log shortened",
            )
            self.assertFalse(evidence["upstream"]["available"])
            self.assertEqual(evidence["upstream"]["reason"], "log_shortened")
        with self.subTest(name="log_unreadable_before"):
            error, evidence = self.run_messages_case_failure(
                case, record, self.messages_response("mock-flash"), headers,
                records_side_effect=[json.JSONDecodeError("bad", "doc", 0), [record]],
                pattern="mock request log unreadable",
            )
            self.assertIn("mock_log_error_before", evidence)
            self.assertFalse(evidence["upstream"]["available"])
            self.assertEqual(evidence["checks"]["response_model"]["status"], "passed")

    def test_messages_dev_case_rejects_invalid_response_shapes(self):
        case = self.fixture_case("dev-commit-zh")
        body = integration_mock.dev_messages_body(case)
        record = self.messages_record(case, body, "mock-flash")
        headers = self.messages_headers()
        invalid_responses = {
            "empty_content": (self.messages_response("mock-flash", content=[]), "no content blocks"),
            "empty_text": (
                self.messages_response("mock-flash", content=[{"type": "text", "text": ""}]),
                "text is empty",
            ),
            "whitespace_text": (
                self.messages_response("mock-flash", content=[{"type": "text", "text": " \n\t "}]),
                "text is empty",
            ),
            "wrong_text": (self.messages_response("mock-flash", text="different"), "text mismatch"),
            "wrong_stop_reason": (
                self.messages_response("mock-flash", stop_reason="max_tokens"),
                "terminal mismatch",
            ),
            "tool_use_response": (
                self.messages_response("mock-flash", stop_reason="tool_use", content=[
                    {"type": "tool_use", "id": "x", "name": "y", "input": {}},
                ]),
                "terminal mismatch",
            ),
            "unknown_block": (
                self.messages_response("mock-flash", content=[{"type": "thinking", "thinking": "x"}]),
                "unexpected type",
            ),
            "missing_usage": (
                {k: v for k, v in self.messages_response("mock-flash").items() if k != "usage"},
                "usage mismatch",
            ),
            "wrong_usage": (
                self.messages_response("mock-flash", usage={"input_tokens": 20}),
                "usage mismatch",
            ),
            "error_object": ({"type": "error", "error": {"type": "api_error", "message": "boom"}}, "envelope"),
            "wrong_model": (self.messages_response("mock-step-5"), "response model mismatch"),
        }
        for name, (payload, pattern) in invalid_responses.items():
            with self.subTest(name=name):
                error, evidence = self.run_messages_case_failure(
                    case, record, payload, headers, pattern=pattern,
                )
                self.assertTrue(evidence["upstream"]["available"])
                self.assertIn("observed", evidence["router_response"])
        with self.subTest(name="bad_json"):
            error, evidence = self.run_messages_case_failure(
                case, record, None, headers, raw="{bad", pattern="invalid Messages JSON response",
            )
            self.assertEqual(evidence["router_response"]["observed"]["parse_error"], True)
            self.assertEqual(evidence["checks"]["response_json"]["status"], "failed")
            self.assertTrue(evidence["upstream"]["available"])
        with self.subTest(name="wrong_content_type"):
            self.run_messages_case_failure(
                case, record, self.messages_response("mock-flash"),
                {**headers, "content-type": "text/plain"}, pattern="Content-Type",
            )

    def test_messages_dev_case_success_evidence_redacts_prompts_inputs_and_secrets(self):
        case = self.fixture_case("b2-read-config-zh")
        body = integration_mock.dev_messages_body(case)
        record = self.messages_record(
            case, body, "mock-step-5", messages=self.router_messages(body),
            upstream_tool_choice={"type": "auto"},
        )
        headers = self.messages_headers("step5", "step5-default")
        row = self.run_messages_case(
            case, record, self.messages_tool_response("mock-step-5"), headers, policy="baseline",
        )
        serialized = json.dumps(row, ensure_ascii=False)
        for forbidden in (
            "读取当前项目的", "config/settings.py", "router_base_url", "mock/note.txt",
            "validation-only", "Bearer ", "x-api-key", "def merge_sorted_lists",
        ):
            with self.subTest(forbidden=forbidden):
                self.assertNotIn(forbidden, serialized)
        self.assertEqual(row["evidence"]["checks"]["tool_use_contract"]["status"], "passed")
        self.assertEqual(row["evidence"]["expected_terminal_from_upstream"]["tool_input_keys"], ["path"])

    def test_run_dev_matrix_preserves_completed_rows_and_failure_context(self):
        cases = [
            {"case_id": "ok-case", "group": "r1", "category": "r1_positive", "requested_model": "step-router",
             "baseline": {"logical_model": "step5", "acceptable_decisions": ["step5-default"]},
             "candidate": {"logical_model": "step37-flash", "acceptable_decisions": ["flash-dev-light"]}},
            {"case_id": "bad-case", "group": "r1", "category": "r1_review", "requested_model": "step-router",
             "baseline": {"logical_model": "step5", "acceptable_decisions": ["step5-default"]},
             "candidate": {"logical_model": "step5", "acceptable_decisions": ["step5-complex"]}},
            {"case_id": "never-case", "group": "r1", "category": "r1_review", "requested_model": "step-router",
             "baseline": {"logical_model": "step5", "acceptable_decisions": ["step5-default"]},
             "candidate": {"logical_model": "step5", "acceptable_decisions": ["step5-complex"]}},
        ]
        progress = {}
        with patch.object(integration_mock, "load_dev_cases", return_value=cases), patch.object(
            integration_mock, "read_records", return_value=[],
        ), patch.object(
            integration_mock,
            "run_dev_case_messages",
            side_effect=[{"case_id": "ok-case", "status": "PASS", "mock_requests_delta": 1}, AssertionError("boom")],
        ):
            with self.assertRaisesRegex(AssertionError, "boom"):
                integration_mock.run_dev_matrix(1, Path("unused"), "lightweight-dev", "messages", progress=progress)
        matrix = progress["matrix"]
        self.assertEqual([row["case_id"] for row in matrix["completed"]], ["ok-case"])
        self.assertEqual(matrix["completed_case_ids"], ["ok-case"])
        self.assertEqual(matrix["failed_case_ids"], ["bad-case"])
        self.assertEqual(matrix["failed"][0]["case_id"], "bad-case")
        self.assertEqual(matrix["current"]["case_id"], "bad-case")
        self.assertEqual(matrix["current"]["error"], "boom")
        self.assertEqual(matrix["not_run"], ["never-case"])
        self.assertEqual(
            set(matrix["completed_case_ids"]) | set(matrix["failed_case_ids"]) | set(matrix["not_run"]),
            {"ok-case", "bad-case", "never-case"},
        )


class MatrixStateTests(unittest.TestCase):
    def run_matrix(self, fail_index: int | None) -> tuple[dict, list[dict]]:
        cases = integration_mock.load_dev_cases()
        rows = [
            {
                "case_id": case["case_id"],
                "status": "PASS",
                "provider_model": "mock-step-5",
                "mock_path": "/step_plan/v1/messages",
                "mock_requests_delta": 1,
            }
            for case in cases
        ]
        if fail_index is None:
            side_effect = rows
        else:
            side_effect = rows[:fail_index] + [AssertionError("matrix boom")] + rows[fail_index + 1:]
        progress: dict = {}
        with patch.object(integration_mock, "load_dev_cases", return_value=cases), patch.object(
            integration_mock, "read_records", return_value=[],
        ), patch.object(integration_mock, "run_dev_case_messages", side_effect=side_effect):
            if fail_index is None:
                result = integration_mock.run_dev_matrix(
                    1, Path("unused"), "baseline", "messages", progress=progress,
                )
                self.assertEqual(result["cases"], 100)
            else:
                with self.assertRaisesRegex(AssertionError, "matrix boom"):
                    integration_mock.run_dev_matrix(
                        1, Path("unused"), "baseline", "messages", progress=progress,
                    )
        return progress["matrix"], rows

    def assert_disjoint_complete(self, matrix: dict, passed: int, failed: int, not_run: int) -> None:
        expected = matrix["expected_case_ids"]
        self.assertEqual(len(expected), 100)
        self.assertEqual(len(matrix["completed_case_ids"]), passed)
        self.assertEqual(len(matrix["failed_case_ids"]), failed)
        self.assertEqual(len(matrix["not_run"]), not_run)
        self.assertEqual(passed + failed + not_run, 100)
        completed = set(matrix["completed_case_ids"])
        failed_ids = set(matrix["failed_case_ids"])
        not_run_ids = set(matrix["not_run"])
        self.assertFalse(completed & failed_ids)
        self.assertFalse(completed & not_run_ids)
        self.assertFalse(failed_ids & not_run_ids)
        self.assertEqual(completed | failed_ids | not_run_ids, set(expected))
        self.assertEqual(len(completed) + len(failed_ids) + len(not_run_ids), 100)

    def test_first_case_failure_is_0_pass_1_fail_99_not_run(self):
        matrix, _ = self.run_matrix(0)
        self.assert_disjoint_complete(matrix, 0, 1, 99)

    def test_seventeenth_case_failure_is_16_pass_1_fail_83_not_run(self):
        matrix, _ = self.run_matrix(16)
        self.assert_disjoint_complete(matrix, 16, 1, 83)
        self.assertEqual(matrix["failed_case_ids"], ["b2-read-config-zh"])

    def test_last_case_failure_is_99_pass_1_fail_0_not_run(self):
        matrix, _ = self.run_matrix(99)
        self.assert_disjoint_complete(matrix, 99, 1, 0)

    def test_all_cases_pass_has_no_failed_or_not_run(self):
        matrix, _ = self.run_matrix(None)
        self.assert_disjoint_complete(matrix, 100, 0, 0)
        self.assertEqual(matrix["failed"], [])
        self.assertEqual(matrix["current"], None)

    def test_duplicate_case_ids_are_rejected(self):
        cases = integration_mock.load_dev_cases()
        duplicated = [dict(cases[0]), dict(cases[0])]
        with patch.object(integration_mock, "load_dev_cases", return_value=duplicated):
            with self.assertRaisesRegex(AssertionError, "duplicate case_id"):
                integration_mock.run_dev_matrix(1, Path("unused"), "baseline", "messages", progress={})


class MatrixStatisticsTests(unittest.TestCase):
    def setUp(self):
        self.cases = integration_mock.load_dev_cases()

    def completed_row(self, case: dict, policy: str) -> dict:
        expected = integration_mock.policy_expectation(case, policy)
        model = expected["logical_model"]
        decision = expected["acceptable_decisions"][0]
        has_tools = bool(case.get("optional_tools"))
        return {
            "case_id": case["case_id"],
            "status": "PASS",
            "policy": policy,
            "selected_model": model,
            "decision": decision,
            "provider_model": integration_mock.PROVIDER_MODELS[model],
            "response_kind": "tool_use" if has_tools else "text",
            "stop_reason": "tool_use" if has_tools else "end_turn",
            "request_has_tools": has_tools,
            "mock_tool_use": has_tools,
            "router_materialized_tool_choice": has_tools,
            "messages_transit_status": "strict_shape_equal",
            "strict_shape_equal": True,
            "equivalent_after_tool_result_split": False,
            "tool_choice_transit_ok": True,
            "auth_ok": True,
            "transit_ok": True,
            "tools_transit_ok": True,
            "usage_ok": True,
            "mock_requests_delta": 1,
            "evidence": {"checks": {}},
        }

    def build_matrix(
        self, policy: str = "baseline", executed: int | None = None,
        failure: dict | None = None, model_overrides: dict[int, str] | None = None,
    ) -> dict:
        cases = self.cases
        if executed is None:
            executed = len(cases)
        model_overrides = model_overrides or {}
        completed: list[dict] = []
        completed_ids: list[str] = []
        failed: list[dict] = []
        failed_ids: list[str] = []
        for index, case in enumerate(cases):
            if failure is not None and index == failure["index"]:
                expected = integration_mock.policy_expectation(case, policy)
                selected = failure.get("selected_model", expected["logical_model"])
                decision = failure.get("decision", expected["acceptable_decisions"][0])
                failed.append({
                    "case_id": case["case_id"],
                    "error": failure.get("error", "boom"),
                    "evidence": {
                        "router_response": {
                            "selected_model": selected,
                            "selected_decision": decision,
                        },
                        "checks": failure.get("checks", {"messages_transit": {"status": "failed"}}),
                        "upstream": {"request": {"model": "mock-step-5"}},
                    },
                })
                failed_ids.append(case["case_id"])
            elif index < executed:
                row = self.completed_row(case, policy)
                if index in model_overrides:
                    override = model_overrides[index]
                    row["selected_model"] = override
                    row["provider_model"] = integration_mock.PROVIDER_MODELS[override]
                completed.append(row)
                completed_ids.append(case["case_id"])
        seen = set(completed_ids) | set(failed_ids)
        not_run = [case["case_id"] for case in cases if case["case_id"] not in seen]
        return {
            "expected_cases": len(cases),
            "expected_case_ids": [case["case_id"] for case in cases],
            "completed": completed,
            "completed_case_ids": completed_ids,
            "failed": failed,
            "failed_case_ids": failed_ids,
            "not_run": not_run,
            "current": None,
        }

    def test_all_pass_statistics_for_both_policies(self):
        for policy, total_step5, total_flash, auto_step5, auto_flash, allow_step5, allow_flash in (
            ("baseline", 79, 21, 77, 20, 36, 9),
            ("lightweight-dev", 63, 37, 61, 36, 8, 37),
        ):
            with self.subTest(policy=policy):
                matrix = self.build_matrix(policy, len(self.cases))
                results = integration_mock.results_from_matrix_progress(self.cases, matrix, policy)
                stats = integration_mock.compute_matrix_statistics(self.cases, policy, results)
                self.assertEqual(stats["total"], 100)
                self.assertEqual(stats["executed"], 100)
                self.assertEqual(stats["passed"], 100)
                self.assertEqual(stats["failed"], 0)
                self.assertEqual(stats["not_run"], 0)
                self.assertEqual(stats["all"]["actual_step5"], total_step5)
                self.assertEqual(stats["all"]["actual_flash"], total_flash)
                self.assertEqual(stats["auto_only"]["total"], 97)
                self.assertEqual(stats["auto_only"]["actual_step5"], auto_step5)
                self.assertEqual(stats["auto_only"]["actual_flash"], auto_flash)
                self.assertEqual(stats["explicit_or_legacy"]["total"], 3)
                self.assertEqual(stats["allow_flash"]["total"], 45)
                self.assertEqual(stats["allow_flash"]["actual_step5"], allow_step5)
                self.assertEqual(stats["allow_flash"]["actual_flash"], allow_flash)
                self.assertEqual(stats["must_step5"]["total"], 47)
                self.assertEqual(stats["held_out"]["total"], 8)
                self.assertEqual(stats["held_out"]["executed"], 8)
                self.assertEqual(stats["held_out"]["status"], "OBSERVED")
                self.assertEqual(stats["held_out"]["coverage_rate"], 1.0)
                self.assertEqual(stats["tool_history_continuation"]["total"], 8)
                self.assertEqual(stats["tool_history_continuation"]["actual_step5"], 8)
                self.assertTrue(stats["tool_history_continuation"]["all_observed_step5"])
                self.assertEqual(stats["tools_declared"]["total"], 15)
                self.assertEqual(stats["tools_declared"]["request_has_tools_count"], 15)
                self.assertEqual(stats["tools_declared"]["mock_tool_use_count"], 15)
                self.assertEqual(stats["by_group"]["original"]["total"], 62)
                self.assertEqual(stats["by_group"]["r1"]["total"], 26)
                self.assertEqual(stats["by_group"]["r5"]["total"], 12)
                self.assertEqual(stats["route_mismatch_count"], 0)
                self.assertEqual(stats["transport_or_protocol_failure_count"], 0)
                self.assertEqual(stats["anomalies"], [])
                self.assertFalse(stats["by_category"]["held_out"]["actual_flash"] is None)
        baseline_results = integration_mock.results_from_matrix_progress(
            self.cases, self.build_matrix("baseline", len(self.cases)), "baseline",
        )
        baseline_stats = integration_mock.compute_matrix_statistics(self.cases, "baseline", baseline_results)
        self.assertEqual(baseline_stats["allow_flash"]["other_policy"], "lightweight-dev")
        self.assertEqual(baseline_stats["allow_flash"]["other_policy_expected_flash_static"], 37)
        self.assertEqual(baseline_stats["allow_flash"]["other_policy_expected_flash_executed"], 37)
        self.assertEqual(baseline_stats["allow_flash"]["actual_step5_other_policy_expected_flash"], 30)
        self.assertEqual(baseline_stats["allow_flash"]["actual_step5_other_policy_expected_step5"], 6)
        self.assertEqual(baseline_stats["allow_flash"]["actual_flash_other_policy_expected_flash"], 7)
        self.assertEqual(baseline_stats["allow_flash"]["actual_flash_other_policy_expected_step5"], 2)
        self.assertEqual(baseline_stats["must_step5"]["error_downgrade_count"], 12)
        self.assertEqual(len(baseline_stats["must_step5"]["error_downgrade_case_ids"]), 12)
        self.assertEqual(baseline_stats["held_out"]["actual_flash"], 3)
        self.assertEqual(baseline_stats["held_out"]["actual_step5"], 5)
        candidate_results = integration_mock.results_from_matrix_progress(
            self.cases, self.build_matrix("lightweight-dev", len(self.cases)), "lightweight-dev",
        )
        candidate_stats = integration_mock.compute_matrix_statistics(
            self.cases, "lightweight-dev", candidate_results,
        )
        self.assertEqual(candidate_stats["must_step5"]["error_downgrade_count"], 0)
        self.assertEqual(candidate_stats["allow_flash"]["actual_step5_other_policy_expected_flash"], 2)
        self.assertEqual(candidate_stats["allow_flash"]["actual_flash_other_policy_expected_flash"], 7)
        self.assertEqual(candidate_stats["allow_flash"]["actual_flash_other_policy_expected_step5"], 30)
        self.assertEqual(candidate_stats["held_out"]["actual_flash"], 6)
        self.assertEqual(candidate_stats["held_out"]["actual_step5"], 2)

    def test_partial_matrix_statistics_never_report_unexecuted_zero(self):
        matrix = self.build_matrix(
            "baseline", executed=44, failure={"index": 43},
        )
        results = integration_mock.results_from_matrix_progress(self.cases, matrix, "baseline")
        self.assertEqual(results["completed"], 43)
        self.assertEqual(results["failed"], 1)
        self.assertEqual(results["not_run"], 56)
        failed = next(item for item in results["results"] if item["case_id"] == self.cases[43]["case_id"])
        self.assertEqual(failed["status"], "FAIL")
        self.assertEqual(failed["failure_category"], "transport_or_protocol_failure")
        self.assertTrue(failed["route_matches_expected"])
        stats = integration_mock.compute_matrix_statistics(self.cases, "baseline", results)
        self.assertEqual(stats["executed"], 44)
        self.assertEqual(stats["passed"], 43)
        self.assertEqual(stats["failed"], 1)
        self.assertEqual(stats["not_run"], 56)
        self.assertEqual(stats["allow_flash"]["total"], 45)
        self.assertEqual(stats["allow_flash"]["executed"], 22)
        self.assertEqual(stats["allow_flash"]["not_run"], 23)
        self.assertEqual(stats["allow_flash"]["actual_flash"], 2)
        self.assertEqual(stats["allow_flash"]["actual_step5"], 20)
        self.assertEqual(stats["allow_flash"]["other_policy_expected_flash_executed"], 16)
        self.assertEqual(stats["allow_flash"]["actual_step5_other_policy_expected_flash"], 16)
        self.assertEqual(stats["allow_flash"]["actual_step5_other_policy_expected_step5"], 4)
        self.assertEqual(stats["allow_flash"]["actual_flash_other_policy_expected_step5"], 2)
        self.assertEqual(stats["allow_flash"]["other_policy_expected_flash_static"], 37)
        self.assertEqual(stats["must_step5"]["executed"], 20)
        self.assertEqual(stats["must_step5"]["not_run"], 27)
        self.assertEqual(stats["must_step5"]["error_downgrade_count"], 2)
        self.assertEqual(
            stats["must_step5"]["error_downgrade_case_ids"],
            ["complex-review-pr-en", "neg-summary-compat-zh"],
        )
        self.assertEqual(stats["held_out"]["total"], 8)
        self.assertEqual(stats["held_out"]["executed"], 0)
        self.assertEqual(stats["held_out"]["status"], "NOT_RUN")
        self.assertIsNone(stats["held_out"]["coverage_rate"])
        self.assertIsNone(stats["held_out"]["executed_rate"])
        self.assertIsNone(stats["held_out"]["not_run_rate"])
        self.assertIsNone(stats["held_out"]["actual_flash"])
        self.assertIsNone(stats["held_out"]["actual_step5"])
        self.assertEqual(stats["held_out"]["expected_flash"], 3)
        self.assertEqual(stats["held_out"]["expected_step5"], 5)
        self.assertEqual(stats["tool_history_continuation"]["executed"], 4)
        self.assertEqual(stats["tool_history_continuation"]["not_run"], 4)
        self.assertTrue(stats["tool_history_continuation"]["all_observed_step5"])
        self.assertEqual(stats["transport_or_protocol_failure_count"], 1)
        self.assertEqual(stats["transport_or_protocol_failure_case_ids"], ["tool-loop-parallel"])
        self.assertEqual(stats["route_mismatch_count"], 0)
        self.assertEqual(len(stats["not_run_case_ids"]), 56)
        self.assertEqual(stats["not_run_case_ids"][0], self.cases[44]["case_id"])

    def test_failure_classification_and_route_mismatch(self):
        matrix = self.build_matrix("baseline", executed=100, failure=None)
        matrix["completed"] = matrix["completed"][:97]
        matrix["completed_case_ids"] = matrix["completed_case_ids"][:97]
        failed_cases = self.cases[97:100]
        matrix["failed"] = [
            {
                "case_id": failed_cases[0]["case_id"], "error": "route mismatch",
                "evidence": {
                    "router_response": {"selected_model": "step37-flash", "selected_decision": "flash-simple"},
                    "checks": {"router_selected_model": {"status": "failed"}},
                    "upstream": {"request": {"model": "mock-flash"}},
                },
            },
            {
                "case_id": failed_cases[1]["case_id"], "error": "terminal",
                "evidence": {
                    "router_response": {
                        "selected_model": integration_mock.policy_expectation(failed_cases[1], "baseline")["logical_model"],
                        "selected_decision": integration_mock.policy_expectation(failed_cases[1], "baseline")["acceptable_decisions"][0],
                    },
                    "checks": {"response_terminal": {"status": "failed"}},
                    "upstream": {"request": {"model": "mock-step-5"}},
                },
            },
            {
                "case_id": failed_cases[2]["case_id"], "error": "build",
                "evidence": {
                    "router_response": {"selected_model": None, "selected_decision": None},
                    "checks": {"request_build": {"status": "failed"}},
                    "upstream": {"available": False},
                },
            },
        ]
        matrix["failed_case_ids"] = [case["case_id"] for case in failed_cases]
        matrix["not_run"] = []
        results = integration_mock.results_from_matrix_progress(self.cases, matrix, "baseline")
        stats = integration_mock.compute_matrix_statistics(self.cases, "baseline", results)
        self.assertEqual(stats["failed"], 3)
        self.assertEqual(stats["route_mismatch_count"], 1)
        self.assertEqual(stats["transport_or_protocol_failure_count"], 2)
        self.assertEqual(stats["route_mismatch_case_ids"], [failed_cases[0]["case_id"]])
        self.assertEqual(
            stats["transport_or_protocol_failure_case_ids"],
            [failed_cases[1]["case_id"], failed_cases[2]["case_id"]],
        )
        self.assertEqual(stats["all"]["executed"], 100)
        self.assertEqual(stats["held_out"]["executed"], 8)
        self.assertEqual(stats["held_out"]["status"], "OBSERVED")

    def test_results_from_matrix_progress_rejects_invalid_partitions(self):
        valid = self.build_matrix("baseline", executed=2)
        bad_matrices = []
        dup = copy.deepcopy(valid)
        dup["not_run"].append(dup["completed_case_ids"][0])
        bad_matrices.append(("overlap", dup))
        missing = copy.deepcopy(valid)
        missing["not_run"].pop()
        bad_matrices.append(("missing", missing))
        unknown = copy.deepcopy(valid)
        unknown["not_run"].append("unknown-case")
        bad_matrices.append(("unknown", unknown))
        dup_in_not_run = copy.deepcopy(valid)
        dup_in_not_run["not_run"].append(dup_in_not_run["not_run"][0])
        bad_matrices.append(("duplicate_not_run", dup_in_not_run))
        mismatch_ids = copy.deepcopy(valid)
        mismatch_ids["completed_case_ids"] = list(reversed(mismatch_ids["completed_case_ids"]))
        bad_matrices.append(("completed_ids_order", mismatch_ids))
        bad_expected = copy.deepcopy(valid)
        bad_expected["expected_case_ids"] = bad_expected["expected_case_ids"][:-1]
        bad_matrices.append(("expected_ids", bad_expected))
        non_pass = copy.deepcopy(valid)
        non_pass["completed"][0]["status"] = "FAIL"
        bad_matrices.append(("completed_not_pass", non_pass))
        wrong_policy = copy.deepcopy(valid)
        wrong_policy["completed"][0]["policy"] = "lightweight-dev"
        bad_matrices.append(("completed_policy", wrong_policy))
        bad_count = copy.deepcopy(valid)
        bad_count["expected_cases"] = 999
        bad_matrices.append(("expected_cases", bad_count))
        for name, matrix in bad_matrices:
            with self.subTest(name=name):
                with self.assertRaises(AssertionError):
                    integration_mock.results_from_matrix_progress(self.cases, matrix, "baseline")
        with self.assertRaises(AssertionError):
            integration_mock.results_from_matrix_progress(self.cases, valid, "unknown")
        with self.assertRaises(AssertionError):
            integration_mock.results_from_matrix_progress(self.cases, None, "baseline")

    def test_compute_matrix_statistics_rejects_invalid_results(self):
        matrix = self.build_matrix("baseline", executed=4)
        results = integration_mock.results_from_matrix_progress(self.cases, matrix, "baseline")
        mutations = {
            "wrong_policy": lambda d: d.update(policy="lightweight-dev"),
            "wrong_digest": lambda d: d.update(fixture_digest="0" * 64),
            "duplicate": lambda d: d["results"].append(copy.deepcopy(d["results"][0])),
            "missing": lambda d: d["results"].pop(),
            "unknown": lambda d: d["results"][0].update(case_id="unknown-case"),
            "invalid_status": lambda d: d["results"][0].update(status="MAYBE"),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                doc = copy.deepcopy(results)
                mutate(doc)
                with self.assertRaises(AssertionError):
                    integration_mock.compute_matrix_statistics(self.cases, "baseline", doc)
        with self.assertRaises(AssertionError):
            integration_mock.compute_matrix_statistics(self.cases, "baseline", None)

    def test_policy_transitions_pair_by_case_id_and_report_unpaired(self):
        cases = self.cases[:6]
        baseline = integration_mock.results_from_matrix_progress(
            cases, {
                "expected_cases": 6,
                "expected_case_ids": [c["case_id"] for c in cases],
                "completed": [
                    {"case_id": cases[0]["case_id"], "status": "PASS", "selected_model": "step5", "decision": cases[0]["baseline"]["acceptable_decisions"][0]},
                    {"case_id": cases[1]["case_id"], "status": "PASS", "selected_model": "step5", "decision": cases[1]["baseline"]["acceptable_decisions"][0]},
                    {"case_id": cases[2]["case_id"], "status": "PASS", "selected_model": "step37-flash", "decision": cases[2]["baseline"]["acceptable_decisions"][0]},
                    {"case_id": cases[3]["case_id"], "status": "PASS", "selected_model": "step37-flash", "decision": cases[3]["baseline"]["acceptable_decisions"][0]},
                ],
                "completed_case_ids": [cases[i]["case_id"] for i in range(4)],
                "failed": [{"case_id": cases[5]["case_id"], "error": "x", "evidence": {"router_response": {"selected_model": None, "selected_decision": None}, "checks": {"http_status": {"status": "failed"}}}}],
                "failed_case_ids": [cases[5]["case_id"]],
                "not_run": [cases[4]["case_id"]],
                "current": None,
            }, "baseline",
        )
        candidate = integration_mock.results_from_matrix_progress(
            cases, {
                "expected_cases": 6,
                "expected_case_ids": [c["case_id"] for c in cases],
                "completed": [
                    {"case_id": cases[0]["case_id"], "status": "PASS", "selected_model": "step37-flash", "decision": cases[0]["candidate"]["acceptable_decisions"][0]},
                    {"case_id": cases[1]["case_id"], "status": "PASS", "selected_model": "step5", "decision": cases[1]["candidate"]["acceptable_decisions"][0]},
                    {"case_id": cases[2]["case_id"], "status": "PASS", "selected_model": "step5", "decision": cases[2]["candidate"]["acceptable_decisions"][0]},
                    {"case_id": cases[3]["case_id"], "status": "PASS", "selected_model": "step37-flash", "decision": cases[3]["candidate"]["acceptable_decisions"][0]},
                ],
                "completed_case_ids": [cases[i]["case_id"] for i in range(4)],
                "failed": [{"case_id": cases[5]["case_id"], "error": "x", "evidence": {"router_response": {"selected_model": "step5", "selected_decision": cases[5]["candidate"]["acceptable_decisions"][0]}, "checks": {"response_terminal": {"status": "failed"}}}}],
                "failed_case_ids": [cases[5]["case_id"]],
                "not_run": [cases[4]["case_id"]],
                "current": None,
            }, "lightweight-dev",
        )
        transitions = integration_mock.compute_policy_transitions(cases, baseline, cases, candidate)
        self.assertEqual(transitions["status"], "OBSERVED")
        self.assertEqual(transitions["paired_count"], 4)
        self.assertEqual(transitions["unpaired_count"], 2)
        self.assertEqual(transitions["transitions"], {
            "step5->step5": 1, "step5->flash": 1, "flash->step5": 1, "flash->flash": 1,
        })
        self.assertEqual(transitions["net_flash_change"], 0)
        self.assertEqual(transitions["baseline_flash_in_paired"], 2)
        self.assertEqual(transitions["candidate_flash_in_paired"], 2)
        reasons = {item["case_id"]: item["reasons"] for item in transitions["unpaired"]}
        self.assertEqual(reasons[cases[4]["case_id"]], ["baseline_not_run", "candidate_not_run"])
        self.assertEqual(reasons[cases[5]["case_id"]], ["baseline_actual_model_unavailable"])
        all_not_run_matrix = {
            "expected_cases": 6,
            "expected_case_ids": [c["case_id"] for c in cases],
            "completed": [], "completed_case_ids": [], "failed": [], "failed_case_ids": [],
            "not_run": [c["case_id"] for c in cases], "current": None,
        }
        not_run_results = integration_mock.results_from_matrix_progress(cases, all_not_run_matrix, "baseline")
        candidate_not_run = integration_mock.results_from_matrix_progress(cases, all_not_run_matrix, "lightweight-dev")
        empty = integration_mock.compute_policy_transitions(cases, not_run_results, cases, candidate_not_run)
        self.assertEqual(empty["status"], "NOT_RUN")
        self.assertEqual(empty["paired_count"], 0)
        self.assertIsNone(empty["net_flash_change"])
        self.assertEqual(set(empty["transitions"].values()), {None})
        self.assertIsNone(empty["baseline_flash_in_paired"])
        self.assertIsNone(empty["candidate_flash_in_paired"])
        self.assertEqual(empty["unpaired_count"], 6)

    def test_policy_transitions_reject_invalid_pairing_inputs(self):
        cases = self.cases[:3]
        matrix = {
            "expected_cases": 3,
            "expected_case_ids": [c["case_id"] for c in cases],
            "completed": [
                {"case_id": cases[i]["case_id"], "status": "PASS", "selected_model": "step5",
                 "decision": cases[i]["baseline"]["acceptable_decisions"][0]}
                for i in range(3)
            ],
            "completed_case_ids": [c["case_id"] for c in cases],
            "failed": [], "failed_case_ids": [], "not_run": [], "current": None,
        }
        baseline = integration_mock.results_from_matrix_progress(cases, matrix, "baseline")
        candidate = integration_mock.results_from_matrix_progress(cases, matrix, "lightweight-dev")
        with self.assertRaises(AssertionError):
            integration_mock.compute_policy_transitions(cases, candidate, cases, baseline)
        with self.assertRaises(AssertionError):
            integration_mock.compute_policy_transitions(cases, baseline, self.cases[1:4], candidate)
        duplicate = copy.deepcopy(baseline)
        duplicate["results"].append(copy.deepcopy(duplicate["results"][0]))
        with self.assertRaises(AssertionError):
            integration_mock.compute_policy_transitions(cases, duplicate, cases, candidate)
        missing = copy.deepcopy(candidate)
        missing["results"].pop()
        with self.assertRaises(AssertionError):
            integration_mock.compute_policy_transitions(cases, baseline, cases, missing)
        wrong_digest = copy.deepcopy(candidate)
        wrong_digest["fixture_digest"] = "0" * 64
        with self.assertRaises(AssertionError):
            integration_mock.compute_policy_transitions(cases, baseline, cases, wrong_digest)
        with self.assertRaises(AssertionError):
            integration_mock.compute_policy_transitions(cases, baseline, cases, None)

    def transition_docs(self, cases, baseline_items, candidate_items):
        digest = integration_mock.fixture_digest(cases)
        return (
            cases,
            {"policy": "baseline", "fixture_digest": digest, "results": baseline_items},
            cases,
            {"policy": "lightweight-dev", "fixture_digest": digest, "results": candidate_items},
        )

    def test_a2_t01_t02_unknown_status_rejected_for_both_arms(self):
        cases = self.cases[:1]
        case_id = cases[0]["case_id"]
        for arm in ("baseline", "candidate"):
            with self.subTest(arm=arm):
                baseline_items = [{"case_id": case_id, "status": "PASS", "selected_model": "step5"}]
                candidate_items = [{"case_id": case_id, "status": "PASS", "selected_model": "step5"}]
                if arm == "baseline":
                    baseline_items[0]["status"] = "UNKNOWN"
                else:
                    candidate_items[0]["status"] = "UNKNOWN"
                args = self.transition_docs(cases, baseline_items, candidate_items)
                with self.assertRaisesRegex(
                    AssertionError, rf"{arm} result {case_id}: invalid status 'UNKNOWN'",
                ):
                    integration_mock.compute_policy_transitions(*args)

    def test_a2_t03_missing_status_rejected_for_both_arms(self):
        cases = self.cases[:1]
        case_id = cases[0]["case_id"]
        for arm in ("baseline", "candidate"):
            with self.subTest(arm=arm):
                baseline_items = [{"case_id": case_id, "status": "PASS", "selected_model": "step5"}]
                candidate_items = [{"case_id": case_id, "status": "PASS", "selected_model": "step5"}]
                target = baseline_items[0] if arm == "baseline" else candidate_items[0]
                target.pop("status")
                args = self.transition_docs(cases, baseline_items, candidate_items)
                with self.assertRaisesRegex(
                    AssertionError, rf"{arm} result {case_id}: missing status",
                ):
                    integration_mock.compute_policy_transitions(*args)

    def test_a2_t04_invalid_status_types_rejected_in_both_statistics_entries(self):
        cases = self.cases[:1]
        case_id = cases[0]["case_id"]
        digest = integration_mock.fixture_digest(cases)
        invalid_values = [None, "", True, False, 0, 1, [], {}, ["PASS"], {"status": "PASS"}]
        for value in invalid_values:
            for arm in ("baseline", "candidate"):
                with self.subTest(value=value, arm=arm):
                    baseline_items = [{"case_id": case_id, "status": "PASS", "selected_model": "step5"}]
                    candidate_items = [{"case_id": case_id, "status": "PASS", "selected_model": "step5"}]
                    target = baseline_items[0] if arm == "baseline" else candidate_items[0]
                    target["status"] = value
                    args = self.transition_docs(cases, baseline_items, candidate_items)
                    with self.assertRaisesRegex(
                        AssertionError, rf"{arm} result {case_id}: invalid status",
                    ):
                        integration_mock.compute_policy_transitions(*args)
                    with self.subTest(value=value, arm=arm, entry="matrix_statistics"):
                        results_doc = {
                            "policy": "baseline",
                            "fixture_digest": digest,
                            "results": [{"case_id": case_id, "status": value, "selected_model": "step5"}],
                        }
                        with self.assertRaisesRegex(AssertionError, "invalid status"):
                            integration_mock.compute_matrix_statistics(cases, "baseline", results_doc)

    def test_a2_t05_not_run_with_selected_model_never_pairs_or_counts_flash(self):
        cases = self.cases[:1]
        case_id = cases[0]["case_id"]
        scenarios = {
            "candidate_not_run_with_flash_model": (
                [{"case_id": case_id, "status": "PASS", "selected_model": "step5"}],
                [{"case_id": case_id, "status": "NOT_RUN", "selected_model": "step37-flash"}],
                ["candidate_not_run"],
            ),
            "baseline_not_run_with_step5_model": (
                [{"case_id": case_id, "status": "NOT_RUN", "selected_model": "step5"}],
                [{"case_id": case_id, "status": "PASS", "selected_model": "step37-flash"}],
                ["baseline_not_run"],
            ),
        }
        for name, (baseline_items, candidate_items, expected_reasons) in scenarios.items():
            with self.subTest(name=name):
                args = self.transition_docs(cases, baseline_items, candidate_items)
                result = integration_mock.compute_policy_transitions(*args)
                self.assertEqual(result["status"], "NOT_RUN")
                self.assertEqual(result["paired_count"], 0)
                self.assertEqual(result["unpaired_count"], 1)
                self.assertEqual(result["unpaired"][0]["reasons"], expected_reasons)
                self.assertEqual(set(result["transitions"].values()), {None})
                self.assertIsNone(result["baseline_flash_in_paired"])
                self.assertIsNone(result["candidate_flash_in_paired"])
                self.assertIsNone(result["net_flash_change"])

    def test_a2_t06_missing_or_invalid_actual_model_is_unpaired_not_flash(self):
        cases = self.cases[:1]
        case_id = cases[0]["case_id"]
        scenarios = [
            ("baseline_missing", {"case_id": case_id, "status": "PASS", "selected_model": None},
             {"case_id": case_id, "status": "PASS", "selected_model": "step5"}, "baseline_actual_model_unavailable"),
            ("baseline_invalid", {"case_id": case_id, "status": "PASS", "selected_model": "gpt-4"},
             {"case_id": case_id, "status": "PASS", "selected_model": "step5"}, "baseline_actual_model_unavailable"),
            ("candidate_missing_fail", {"case_id": case_id, "status": "PASS", "selected_model": "step5"},
             {"case_id": case_id, "status": "FAIL", "selected_model": None}, "candidate_actual_model_unavailable"),
            ("candidate_invalid_list", {"case_id": case_id, "status": "PASS", "selected_model": "step5"},
             {"case_id": case_id, "status": "FAIL", "selected_model": []}, "candidate_actual_model_unavailable"),
        ]
        for name, baseline_item, candidate_item, reason in scenarios:
            with self.subTest(name=name):
                args = self.transition_docs(cases, [baseline_item], [candidate_item])
                result = integration_mock.compute_policy_transitions(*args)
                self.assertEqual(result["status"], "NOT_RUN")
                self.assertEqual(result["paired_count"], 0)
                self.assertEqual(result["unpaired"][0]["reasons"], [reason])
                self.assertEqual(set(result["transitions"].values()), {None})
        with self.subTest(name="fail_with_legal_models_pairs_without_quality_pass"):
            args = self.transition_docs(
                cases,
                [{"case_id": case_id, "status": "FAIL", "selected_model": "step5"}],
                [{"case_id": case_id, "status": "FAIL", "selected_model": "step37-flash"}],
            )
            result = integration_mock.compute_policy_transitions(*args)
            self.assertEqual(result["status"], "OBSERVED")
            self.assertEqual(result["paired_count"], 1)
            self.assertEqual(result["transitions"], {
                "step5->step5": 0, "step5->flash": 1, "flash->step5": 0, "flash->flash": 0,
            })
            self.assertNotIn("quality", result)

    def test_a2_t07_both_not_run_paired_zero_and_counts_not_fabricated(self):
        cases = self.cases[:1]
        case_id = cases[0]["case_id"]
        args = self.transition_docs(
            cases,
            [{"case_id": case_id, "status": "NOT_RUN", "selected_model": "step5"}],
            [{"case_id": case_id, "status": "NOT_RUN", "selected_model": "step37-flash"}],
        )
        result = integration_mock.compute_policy_transitions(*args)
        self.assertEqual(result["status"], "NOT_RUN")
        self.assertEqual(result["paired_count"], 0)
        self.assertEqual(result["unpaired_count"], 1)
        self.assertEqual(result["unpaired"][0]["reasons"], ["baseline_not_run", "candidate_not_run"])
        self.assertEqual(set(result["transitions"].values()), {None})
        self.assertIsNone(result["net_flash_change"])
        self.assertIsNone(result["baseline_flash_in_paired"])
        self.assertIsNone(result["candidate_flash_in_paired"])

    def test_a2_t08_four_legal_model_transitions_unaffected(self):
        cases = self.cases[:4]
        baseline_models = ["step5", "step5", "step37-flash", "step37-flash"]
        candidate_models = ["step5", "step37-flash", "step5", "step37-flash"]
        baseline_items = [
            {"case_id": case["case_id"], "status": "PASS", "selected_model": model}
            for case, model in zip(cases, baseline_models)
        ]
        candidate_items = [
            {"case_id": case["case_id"], "status": "PASS", "selected_model": model}
            for case, model in zip(cases, candidate_models)
        ]
        result = integration_mock.compute_policy_transitions(
            *self.transition_docs(cases, baseline_items, candidate_items),
        )
        self.assertEqual(result["status"], "OBSERVED")
        self.assertEqual(result["paired_count"], 4)
        self.assertEqual(result["unpaired_count"], 0)
        self.assertEqual(result["transitions"], {
            "step5->step5": 1, "step5->flash": 1, "flash->step5": 1, "flash->flash": 1,
        })
        self.assertEqual(result["baseline_flash_in_paired"], 2)
        self.assertEqual(result["candidate_flash_in_paired"], 2)
        self.assertEqual(result["net_flash_change"], 0)

    def test_a2_t09_100_case_static_replay_transitions(self):
        cases = self.cases
        baseline_items = []
        candidate_items = []
        for case in cases:
            baseline_items.append({
                "case_id": case["case_id"], "status": "PASS",
                "selected_model": case["baseline"]["logical_model"],
            })
            candidate_items.append({
                "case_id": case["case_id"], "status": "PASS",
                "selected_model": case["candidate"]["logical_model"],
            })
        self.assertEqual(
            sum(1 for item in baseline_items if item["selected_model"] == "step5"), 79,
        )
        self.assertEqual(
            sum(1 for item in baseline_items if item["selected_model"] == "step37-flash"), 21,
        )
        self.assertEqual(
            sum(1 for item in candidate_items if item["selected_model"] == "step5"), 63,
        )
        self.assertEqual(
            sum(1 for item in candidate_items if item["selected_model"] == "step37-flash"), 37,
        )
        result = integration_mock.compute_policy_transitions(
            *self.transition_docs(cases, baseline_items, candidate_items),
        )
        self.assertEqual(result["status"], "OBSERVED")
        self.assertEqual(result["paired_count"], 100)
        self.assertEqual(result["unpaired_count"], 0)
        self.assertEqual(result["transitions"], {
            "step5->step5": 49, "step5->flash": 30, "flash->step5": 14, "flash->flash": 7,
        })
        self.assertEqual(result["baseline_flash_in_paired"], 21)
        self.assertEqual(result["candidate_flash_in_paired"], 37)
        self.assertEqual(result["net_flash_change"], 16)


class PolicyIdentityTests(unittest.TestCase):
    def render_to(self, directory: Path, policy: str, port: int = 18080, profile: str = "messages") -> Path:
        output = directory / f"{policy}-{port}.yaml"
        env = {
            "STEP_PLAN_BASE_URL": f"http://host.docker.internal:{port}/step_plan/v1",
            "STEP_PLAN_PROTOCOL": "http",
            "STEP_PLAN_API_KEY": "validation-only",
            "STEP5_MODEL_ID": "mock-step-5",
            "STEP37_FLASH_MODEL_ID": "mock-flash",
        }
        render_config(
            ROOT / "config" / "router.yaml", output, env, profile=profile, policy=policy,
        )
        return output

    def test_policy_identity_for_both_policies_and_dynamic_port_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            baseline_path = self.render_to(directory, "baseline", 18080)
            baseline_other_port = self.render_to(directory, "baseline", 28080)
            candidate_path = self.render_to(directory, "lightweight-dev", 18080)
            baseline = integration_mock.build_policy_identity(
                ROOT / "config" / "router.yaml", baseline_path, "baseline", "messages",
            )
            baseline_alt = integration_mock.build_policy_identity(
                ROOT / "config" / "router.yaml", baseline_other_port, "baseline", "messages",
            )
            candidate = integration_mock.build_policy_identity(
                ROOT / "config" / "router.yaml", candidate_path, "lightweight-dev", "messages",
            )
            integration_mock.verify_policy_identity(baseline, "baseline")
            integration_mock.verify_policy_identity(candidate, "lightweight-dev")
            self.assertEqual(baseline["template_sha256"], integration_mock._sha256_file(ROOT / "config" / "router.yaml"))
            self.assertIsNone(baseline["overlay_sha256"])
            self.assertEqual(
                candidate["overlay_sha256"],
                integration_mock._sha256_file(ROOT / "config" / "policies" / "lightweight-dev.yaml"),
            )
            self.assertEqual(baseline["candidate_keyword_signals_present"], [])
            self.assertEqual(baseline["candidate_decisions_present"], [])
            self.assertEqual(
                candidate["candidate_keyword_signals_present"],
                ["dev-provided", "dev-light-task", "dev-guard"],
            )
            self.assertEqual(
                candidate["candidate_decisions_present"],
                ["step5-long-context-flash", "step5-long-context-dev", "flash-dev-light"],
            )
            self.assertNotEqual(baseline["native_recipe_sha256"], candidate["native_recipe_sha256"])
            self.assertNotEqual(baseline["rendered_sha256"], candidate["rendered_sha256"])
            self.assertEqual(baseline["provider_models"], candidate["provider_models"])
            self.assertEqual(baseline["listeners"], candidate["listeners"])
            self.assertEqual(baseline["entrypoint_model_names"], candidate["entrypoint_model_names"])
            self.assertNotEqual(baseline["rendered_sha256"], baseline_alt["rendered_sha256"])
            self.assertEqual(baseline["native_recipe_sha256"], baseline_alt["native_recipe_sha256"])
            self.assertEqual(baseline["provider_models"], baseline_alt["provider_models"])
            self.assertEqual(baseline["listeners"], baseline_alt["listeners"])
            self.assertEqual(baseline["decision_priorities"], baseline_alt["decision_priorities"])
            serialized = json.dumps(baseline["provider_models"], ensure_ascii=False)
            self.assertNotIn("18080", serialized)
            self.assertNotIn("28080", serialized)
            self.assertEqual(
                set(baseline["decision_priorities"]),
                {"step5-complex", "step5-long-history", "step5-history", "step5-tool-loop", "flash-simple", "step5-default"},
            )
            self.assertEqual(candidate["decision_priorities"]["flash-dev-light"], 150)
            self.assertEqual(candidate["decision_priorities"]["step5-long-context-flash"], 311)

    def test_verify_policy_identity_rejects_mismatched_and_tampered_identities(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            baseline_path = self.render_to(directory, "baseline")
            candidate_path = self.render_to(directory, "lightweight-dev")
            baseline = integration_mock.build_policy_identity(
                ROOT / "config" / "router.yaml", baseline_path, "baseline", "messages",
            )
            candidate = integration_mock.build_policy_identity(
                ROOT / "config" / "router.yaml", candidate_path, "lightweight-dev", "messages",
            )
        with self.assertRaises(AssertionError):
            integration_mock.verify_policy_identity(candidate, "baseline")
        with self.assertRaises(AssertionError):
            integration_mock.verify_policy_identity(baseline, "lightweight-dev")
        mutations = {
            "wrong_policy_field": lambda i, p: i.update(policy="lightweight-dev" if p == "baseline" else "baseline"),
            "wrong_profile": lambda i, p: i.update(profile="openai"),
            "template_digest": lambda i, p: i.update(template_sha256="0" * 64),
            "missing_base_signal": lambda i, p: i["keyword_signal_names"].remove("step5-history"),
            "missing_base_decision": lambda i, p: i["decision_names"].remove("step5-default"),
            "priorities_incomplete": lambda i, p: i["decision_priorities"].pop("step5-default"),
            "provider_api_format": lambda i, p: i["provider_models"]["models"][0].update(api_format="openai"),
            "provider_auth": lambda i, p: i["provider_models"]["models"][0]["backend_refs"][0]["auth"].update(header="authorization"),
            "provider_endpoint": lambda i, p: i["provider_models"]["models"][0]["backend_refs"][0]["endpoint"].update(path="/v1/chat"),
            "missing_entrypoint": lambda i, p: i["entrypoint_model_names"].remove("step-router"),
            "listener_without_messages": lambda i, p: i["listeners"][0].update(apis=[]),
        }
        for name, mutate in mutations.items():
            for policy, identity in (("baseline", baseline), ("lightweight-dev", candidate)):
                with self.subTest(name=name, policy=policy):
                    tampered = copy.deepcopy(identity)
                    mutate(tampered, policy)
                    with self.assertRaises(AssertionError):
                        integration_mock.verify_policy_identity(tampered, policy)
        baseline_with_candidate = copy.deepcopy(baseline)
        baseline_with_candidate["keyword_signal_names"].append("dev-provided")
        baseline_with_candidate["decision_names"].append("flash-dev-light")
        baseline_with_candidate["decision_priorities"]["flash-dev-light"] = 150
        with self.assertRaisesRegex(AssertionError, "candidate"):
            integration_mock.verify_policy_identity(baseline_with_candidate, "baseline")
        candidate_missing_signal = copy.deepcopy(candidate)
        candidate_missing_signal["keyword_signal_names"].remove("dev-guard")
        with self.assertRaisesRegex(AssertionError, "missing candidate"):
            integration_mock.verify_policy_identity(candidate_missing_signal, "lightweight-dev")
        candidate_bad_overlay = copy.deepcopy(candidate)
        candidate_bad_overlay["overlay_sha256"] = "0" * 64
        with self.assertRaisesRegex(AssertionError, "overlay"):
            integration_mock.verify_policy_identity(candidate_bad_overlay, "lightweight-dev")
        baseline_bad_overlay = copy.deepcopy(baseline)
        baseline_bad_overlay["overlay_sha256"] = "0" * 64
        with self.assertRaisesRegex(AssertionError, "overlay"):
            integration_mock.verify_policy_identity(baseline_bad_overlay, "baseline")

    def test_build_policy_identity_rejects_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            rendered = self.render_to(directory, "baseline")
            with self.assertRaises(AssertionError):
                integration_mock.build_policy_identity(
                    directory / "missing.yaml", rendered, "baseline", "messages",
                )
            with self.assertRaises(AssertionError):
                integration_mock.build_policy_identity(
                    ROOT / "config" / "router.yaml", directory / "missing.yaml", "baseline", "messages",
                )
            with self.assertRaises(AssertionError):
                integration_mock.build_policy_identity(
                    ROOT / "config" / "router.yaml", rendered, "unknown", "messages",
                )
            invalid = directory / "invalid.yaml"
            invalid.write_text("debug: false\n", encoding="utf-8")
            with self.assertRaises(AssertionError):
                integration_mock.build_policy_identity(
                    ROOT / "config" / "router.yaml", invalid, "baseline", "messages",
                )
            broken = directory / "broken.yaml"
            broken.write_text("not: [valid", encoding="utf-8")
            with self.assertRaises(Exception):
                integration_mock.build_policy_identity(
                    ROOT / "config" / "router.yaml", broken, "baseline", "messages",
                )


class RequestAccountingTests(unittest.TestCase):
    def record(self, model: str, path: str = "/step_plan/v1/messages") -> dict:
        return {
            "path": path,
            "model": model,
            "body": {"model": model},
            "x_api_key_present": True,
            "x_api_key_sha256": authorization_fingerprint("validation-only"),
        }

    def build_ledger(self, records: list[dict], *, matrix_expected: list[str] | None = None) -> list[dict]:
        base_providers = [
            "mock-step-5", "mock-flash", "mock-flash", "mock-flash", "mock-step-5", "mock-step-5",
        ]
        ledger = []
        cursor = 0
        for index, expected_provider in enumerate(base_providers):
            record = records[cursor]
            ledger.append({
                "stage": "base_messages", "label": f"base-{index}",
                "mock_requests_before": cursor, "mock_requests_after": cursor + 1,
                "mock_requests_delta": 1, "expected_provider_model": expected_provider,
                "provider_model": record["model"], "path": record["path"], "status": "PASS",
            })
            cursor += 1
        matrix_records = records[cursor:]
        for index, record in enumerate(matrix_records):
            expected_provider = (
                matrix_expected[index] if matrix_expected is not None else record["model"]
            )
            ledger.append({
                "stage": "dev_matrix", "case_id": f"case-{index}", "case_index": index,
                "mock_requests_before": cursor, "mock_requests_after": cursor + 1,
                "mock_requests_delta": 1, "expected_provider_model": expected_provider,
                "provider_model": record["model"], "path": record["path"], "status": "PASS",
            })
            cursor += 1
        return ledger

    def stats(self, accepted: int, rejected: int = 0, budget: int = 106) -> dict:
        return {
            "enforcement": "hard", "hard_limit": budget,
            "accepted_requests": accepted, "rejected_requests": rejected,
        }

    def account(self, records, ledger, *, budget=None, base=6, matrix=100, initial=None, final=None, **kwargs):
        if initial is None:
            initial = self.stats(0, 0, budget if budget is not None else 106)
        if final is None:
            final = self.stats(len(records) if records is not None else 0, 0, budget if budget is not None else 106)
        return integration_mock.build_request_accounting(
            records, ledger, profile="messages", policy="baseline", run_id="test-run",
            expected_budget=budget, expected_base_requests=base, expected_matrix_cases=matrix,
            stats_initial=initial, stats_final=final, **kwargs,
        )

    def test_base_six_requests_are_three_step5_and_three_flash(self):
        providers = ["mock-step-5", "mock-flash", "mock-flash", "mock-flash", "mock-step-5", "mock-step-5"]
        records = [self.record(provider) for provider in providers]
        ledger = self.build_ledger(records)
        accounting = self.account(records, ledger, budget=6, base=6, matrix=0)
        self.assertEqual(accounting["base_entries"], 6)
        self.assertEqual(accounting["base_provider_model_counts"], {"mock-step-5": 3, "mock-flash": 3})
        self.assertEqual(accounting["base_expected_provider_counts"], {"mock-step-5": 3, "mock-flash": 3})
        self.assertEqual(accounting["unattributed_requests"], 0)
        self.assertEqual(accounting["anomalies"], [])
        integration_mock.verify_messages_accounting(accounting)

    def test_simulated_r1_23_request_distribution_is_20_step5_and_3_flash(self):
        base = ["mock-step-5", "mock-flash", "mock-flash", "mock-flash", "mock-step-5", "mock-step-5"]
        matrix = ["mock-step-5"] * 17
        records = [self.record(provider) for provider in base + matrix]
        ledger = self.build_ledger(records)
        ledger[-1]["status"] = "FAIL"
        accounting = self.account(records, ledger, budget=23, base=6, matrix=17)
        self.assertEqual(accounting["accepted_post_observed"], 23)
        self.assertEqual(accounting["provider_model_counts"], {"mock-step-5": 20, "mock-flash": 3})
        self.assertEqual(accounting["base_provider_model_counts"], {"mock-step-5": 3, "mock-flash": 3})
        self.assertEqual(accounting["matrix_provider_model_counts"], {"mock-step-5": 17})
        self.assertEqual(accounting["anomalies"], [])
        integration_mock.verify_messages_accounting(accounting)

    def test_accounting_anomalies_are_rejected(self):
        base = ["mock-step-5", "mock-flash", "mock-flash", "mock-flash", "mock-step-5", "mock-step-5"]
        records = [self.record(provider) for provider in base + ["mock-step-5"] * 2]
        ledger = self.build_ledger(records)
        scenarios = {}
        duplicate_ledger = copy.deepcopy(ledger)
        duplicate_ledger[1]["mock_requests_after"] = 3
        duplicate_ledger[1]["mock_requests_delta"] = 2
        scenarios["duplicate_post"] = self.account(records, duplicate_ledger, budget=8, base=6, matrix=2)
        scenarios["unattributed"] = self.account(
            records + [self.record("mock-step-5")], ledger, budget=9, base=6, matrix=2,
        )
        wrong_path_records = copy.deepcopy(records)
        wrong_path_records[0]["path"] = "/step_plan/v1/chat/completions"
        wrong_path_ledger = copy.deepcopy(ledger)
        wrong_path_ledger[0]["path"] = "/step_plan/v1/chat/completions"
        scenarios["wrong_path"] = self.account(wrong_path_records, wrong_path_ledger, budget=8, base=6, matrix=2)
        unknown_provider_records = copy.deepcopy(records)
        unknown_provider_records[0]["model"] = "mock-other"
        unknown_provider_ledger = copy.deepcopy(ledger)
        unknown_provider_ledger[0]["provider_model"] = "mock-other"
        scenarios["unknown_provider"] = self.account(
            unknown_provider_records, unknown_provider_ledger, budget=8, base=6, matrix=2,
        )
        scenarios["log_missing"] = self.account(None, ledger, budget=8, base=6, matrix=2)
        scenarios["count_mismatch"] = self.account(records, ledger, budget=9, base=6, matrix=2)
        scenarios["stats_rejected"] = self.account(
            records, ledger, budget=8, base=6, matrix=2,
            initial=self.stats(0, 0, 8), final=self.stats(8, 1, 8),
        )
        scenarios["stats_unlimited"] = self.account(
            records, ledger, budget=8, base=6, matrix=2,
            initial={"enforcement": "disabled", "hard_limit": None, "accepted_requests": 0, "rejected_requests": 0},
            final=self.stats(8, 0, 8),
        )
        scenarios["stats_wrong_limit"] = self.account(
            records, ledger, budget=8, base=6, matrix=2,
            initial=self.stats(0, 0, 8), final=self.stats(8, 0, 9),
        )
        scenarios["stats_initial_nonzero"] = self.account(
            records, ledger, budget=8, base=6, matrix=2,
            initial=self.stats(1, 0, 8), final=self.stats(8, 0, 8),
        )
        scenarios["stats_unavailable"] = self.account(
            records, ledger, budget=8, base=6, matrix=2,
            initial=self.stats(0, 0, 8), final=None,
        )
        scenarios["stats_unavailable"]["stats_final"] = None
        scenarios["stats_unavailable"]["anomalies"].append("final_stats_unavailable")
        mismatch_ledger = self.build_ledger(
            records, matrix_expected=["mock-flash", "mock-step-5"],
        )
        scenarios["provider_mismatch"] = self.account(records, mismatch_ledger, budget=8, base=6, matrix=2)
        for name, accounting in scenarios.items():
            with self.subTest(name=name):
                self.assertTrue(accounting["anomalies"], f"{name} did not record anomalies")
                with self.assertRaisesRegex(AssertionError, "Messages request accounting failed"):
                    integration_mock.verify_messages_accounting(accounting)

    def test_initial_stats_validation(self):
        integration_mock.verify_mock_stats_initial(self.stats(0, 0, 106), 106)
        invalid = [
            {"enforcement": "disabled", "hard_limit": None, "accepted_requests": 0, "rejected_requests": 0},
            {"enforcement": "hard", "hard_limit": 105, "accepted_requests": 0, "rejected_requests": 0},
            {"enforcement": "hard", "hard_limit": 106, "accepted_requests": 1, "rejected_requests": 0},
            {"enforcement": "hard", "hard_limit": 106, "accepted_requests": 0, "rejected_requests": 1},
            None,
        ]
        for stats in invalid:
            with self.subTest(stats=stats):
                with self.assertRaises(AssertionError):
                    integration_mock.verify_mock_stats_initial(stats, 106)


class MessagesLoopbackValidationTests(unittest.TestCase):
    def test_production_runner_through_real_mock_http_and_dummy_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            record_path = Path(tmp) / "mock-requests.jsonl"
            mock_server = ThreadingHTTPServer(("127.0.0.1", 0), MockStepPlanHandler)
            mock_server.record_path = record_path
            mock_server.max_requests = 1
            mock_server.request_limiter = RequestLimiter(1)
            mock_thread = threading.Thread(target=mock_server.serve_forever, args=(0.01,), daemon=True)
            mock_thread.start()
            mock_port = mock_server.server_port
            selected = {
                "logical": "step37-flash", "decision": "flash-dev-light", "provider": "mock-flash",
            }

            class Relay(BaseHTTPRequestHandler):
                def do_POST(self):
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length))
                    upstream = copy.deepcopy(body)
                    upstream["model"] = selected["provider"]
                    if upstream.get("tools") and "tool_choice" not in upstream:
                        upstream["tool_choice"] = {"type": "auto"}
                    for message in upstream.get("messages", []):
                        if isinstance(message, dict) and isinstance(message.get("content"), str):
                            message["content"] = [{"type": "text", "text": message["content"]}]
                    request = Request(
                        f"http://127.0.0.1:{mock_port}/step_plan/v1/messages",
                        data=json.dumps(upstream).encode(),
                        headers={"Content-Type": "application/json", "x-api-key": "validation-only"},
                        method="POST",
                    )
                    with urlopen(request, timeout=5) as response:
                        payload = response.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("x-vsr-selected-model", selected["logical"])
                    self.send_header("x-vsr-selected-decision", selected["decision"])
                    self.send_header("x-vsr-response-path", "upstream")
                    self.end_headers()
                    self.wfile.write(payload)

                def log_message(self, *_args):
                    pass

            relay = ThreadingHTTPServer(("127.0.0.1", 0), Relay)
            relay_thread = threading.Thread(target=relay.serve_forever, args=(0.01,), daemon=True)
            relay_thread.start()
            try:
                case = next(case for case in load_cases() if case["case_id"] == "tools-declared-dev-light")
                row = integration_mock.run_dev_case_messages(
                    relay.server_port, case, "lightweight-dev", record_path, case_index=0,
                )
                self.assertEqual(row["status"], "PASS")
                self.assertEqual(row["selected_model"], "step37-flash")
                self.assertEqual(row["decision"], "flash-dev-light")
                self.assertEqual(row["provider_model"], "mock-flash")
                self.assertEqual(row["response_kind"], "tool_use")
                self.assertEqual(row["tool_use"]["name"], "read_file")
                self.assertEqual(row["tool_use"]["input"]["keys"], ["path"])
                self.assertEqual(row["tool_use"]["input"]["field_types"], {"path": "str"})
                self.assertEqual(row["upstream_tool_choice"], {"present": True, "type": "dict", "semantic": "auto"})
                self.assertTrue(row["router_materialized_tool_choice"])
                self.assertTrue(row["request_has_tools"])
                self.assertTrue(row["mock_tool_use"])
                records = integration_mock.read_records(record_path)
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0]["path"], "/step_plan/v1/messages")
                self.assertTrue(records[0]["x_api_key_present"])
                self.assertEqual(records[0]["x_api_key_sha256"], authorization_fingerprint("validation-only"))
                self.assertEqual(records[0]["body"]["tool_choice"], {"type": "auto"})
                self.assertEqual(records[0]["messages"][0]["content"][0]["type"], "text")
            finally:
                relay.shutdown()
                relay.server_close()
                relay_thread.join()
                mock_server.shutdown()
                mock_server.server_close()
                mock_thread.join()


class HttpFailureStatisticsTests(unittest.TestCase):
    MESSAGES_TEXT = "def merge_sorted_lists(a, b):\n    return sorted(a + b)"

    def case(self, case_id: str) -> dict:
        return next(
            case for case in load_cases() + load_r1_cases() + load_r5_cases()
            if case["case_id"] == case_id
        )

    def response(self, model: str = "mock-step-5") -> dict:
        return {
            "id": "msg-test", "type": "message", "role": "assistant", "model": model,
            "content": [{"type": "text", "text": self.MESSAGES_TEXT}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 20, "output_tokens": 8},
        }

    def headers(self, model: str | None = "step5", decision: str | None = "step5-default") -> dict:
        headers = {"content-type": "application/json", "x-vsr-response-path": "upstream"}
        if model is not None:
            headers["x-vsr-selected-model"] = model
        if decision is not None:
            headers["x-vsr-selected-decision"] = decision
        return headers

    def record(self, case: dict, body: dict, model: str = "mock-step-5") -> dict:
        record_body = copy.deepcopy(body)
        record_body["model"] = model
        return {
            "path": "/step_plan/v1/messages",
            "model": model,
            "x_api_key_present": True,
            "x_api_key_sha256": authorization_fingerprint("validation-only"),
            "authorization_present": False,
            "authorization_sha256": "",
            "messages": copy.deepcopy(record_body["messages"]),
            "tools": copy.deepcopy(record_body.get("tools")),
            "body": record_body,
        }

    def http_error(self, code: int, headers: dict | None = None) -> HTTPError:
        import email.message

        message = email.message.Message()
        for key, value in (headers or {}).items():
            message[key] = value
        body = json.dumps({"type": "error", "error": {"type": "invalid_request_error", "message": "mock failure"}})
        return HTTPError(
            "http://127.0.0.1:1/v1/messages", code, "mock failure", message, io.BytesIO(body.encode()),
        )

    def run_chain(
        self, cases: list[dict], policy: str, post_messages, records: list[dict], *,
        expect_failure: bool = True,
    ) -> tuple[dict, dict, dict]:
        progress: dict = {}
        with patch.object(integration_mock, "load_dev_cases", return_value=cases), patch.object(
            integration_mock, "post_messages", side_effect=post_messages,
        ), patch.object(
            integration_mock, "read_records", side_effect=lambda _path: list(records),
        ):
            if expect_failure:
                with self.assertRaises(AssertionError):
                    integration_mock.run_dev_matrix(
                        1, Path("unused"), policy, "messages", progress=progress,
                    )
            else:
                integration_mock.run_dev_matrix(
                    1, Path("unused"), policy, "messages", progress=progress,
                )
        results = integration_mock.results_from_matrix_progress(cases, progress["matrix"], policy)
        stats = integration_mock.compute_matrix_statistics(cases, policy, results)
        return progress["matrix"], results, stats

    def test_http_400_without_route_headers_is_protocol_failure_not_route_mismatch(self):
        cases = [self.case("complex-review-pr-en"), self.case("dev-commit-zh")]
        records: list[dict] = []

        def post(_port, _body):
            raise self.http_error(400, {"content-type": "application/json"})

        matrix, results, stats = self.run_chain(cases, "baseline", post, records)
        failed = results["results"][0]
        self.assertEqual(failed["status"], "FAIL")
        self.assertIsNone(failed["selected_model"])
        self.assertIsNone(failed["decision"])
        self.assertIsNone(failed["route_matches_expected"])
        self.assertEqual(failed["failure_category"], "transport_or_protocol_failure")
        self.assertIn("http_status", failed["failed_checks"])
        self.assertIn("router_selected_model", failed["failed_checks"])
        self.assertIn("router_decision", failed["failed_checks"])
        self.assertEqual(results["results"][1]["status"], "NOT_RUN")
        self.assertEqual(stats["total"], 2)
        self.assertEqual(stats["executed"], 1)
        self.assertEqual(stats["failed"], 1)
        self.assertEqual(stats["not_run"], 1)
        self.assertEqual(stats["all"]["actual_step5"], 0)
        self.assertEqual(stats["all"]["actual_flash"], 0)
        self.assertEqual(stats["all"]["actual_other"], 1)
        self.assertEqual(stats["route_mismatch_count"], 0)
        self.assertEqual(stats["transport_or_protocol_failure_count"], 1)
        self.assertEqual(stats["must_step5"]["executed"], 1)
        self.assertIsNone(stats["must_step5"]["error_downgrade_count"])
        self.assertEqual(
            stats["must_step5"]["unobserved_model_case_ids"], ["complex-review-pr-en"],
        )

    def test_http_500_without_route_headers_is_protocol_failure(self):
        cases = [self.case("dev-commit-zh")]
        records: list[dict] = []

        def post(_port, _body):
            raise self.http_error(500, {"content-type": "application/json"})

        _matrix, results, stats = self.run_chain(cases, "baseline", post, records)
        failed = results["results"][0]
        self.assertEqual(failed["failure_category"], "transport_or_protocol_failure")
        self.assertIsNone(failed["selected_model"])
        self.assertIsNone(failed["route_matches_expected"])
        self.assertEqual(stats["all"]["actual_other"], 1)
        self.assertEqual(stats["route_mismatch_count"], 0)

    def test_http_200_missing_model_header_still_fails_as_protocol(self):
        cases = [self.case("dev-commit-zh")]
        records: list[dict] = []

        def post(_port, body):
            records.append(self.record(cases[0], body))
            return 200, self.headers(model=None, decision="step5-default"), json.dumps(self.response())

        _matrix, results, stats = self.run_chain(cases, "baseline", post, records)
        failed = results["results"][0]
        self.assertEqual(failed["status"], "FAIL")
        self.assertEqual(failed["failure_category"], "transport_or_protocol_failure")
        self.assertIsNone(failed["selected_model"])
        self.assertEqual(failed["decision"], "step5-default")
        self.assertIsNone(failed["route_matches_expected"])
        self.assertIn("router_selected_model", failed["failed_checks"])
        self.assertNotIn("router_decision", failed["failed_checks"])
        self.assertEqual(stats["all"]["actual_other"], 1)
        self.assertEqual(stats["route_mismatch_count"], 0)

    def test_http_200_missing_decision_header_still_fails_as_protocol(self):
        cases = [self.case("dev-commit-zh")]
        records: list[dict] = []

        def post(_port, body):
            records.append(self.record(cases[0], body))
            return 200, self.headers(model="step5", decision=None), json.dumps(self.response())

        _matrix, results, stats = self.run_chain(cases, "baseline", post, records)
        failed = results["results"][0]
        self.assertEqual(failed["status"], "FAIL")
        self.assertEqual(failed["failure_category"], "transport_or_protocol_failure")
        self.assertEqual(failed["selected_model"], "step5")
        self.assertIsNone(failed["decision"])
        self.assertIsNone(failed["route_matches_expected"])
        self.assertIn("router_decision", failed["failed_checks"])
        self.assertNotIn("router_selected_model", failed["failed_checks"])
        self.assertEqual(stats["all"]["actual_step5"], 1)
        self.assertEqual(stats["all"]["actual_other"], 0)
        self.assertEqual(stats["route_mismatch_count"], 0)

    def test_http_200_wrong_model_is_route_mismatch(self):
        cases = [self.case("dev-commit-zh")]
        records: list[dict] = []

        def post(_port, body):
            records.append(self.record(cases[0], body))
            return 200, self.headers(model="step37-flash", decision="flash-simple"), json.dumps(self.response())

        _matrix, results, stats = self.run_chain(cases, "baseline", post, records)
        failed = results["results"][0]
        self.assertEqual(failed["status"], "FAIL")
        self.assertEqual(failed["failure_category"], "route_mismatch")
        self.assertEqual(failed["selected_model"], "step37-flash")
        self.assertFalse(failed["route_matches_expected"])
        self.assertEqual(stats["route_mismatch_count"], 1)
        self.assertEqual(stats["transport_or_protocol_failure_count"], 0)
        self.assertEqual(stats["all"]["actual_flash"], 1)

    def test_http_200_correct_model_wrong_decision_is_route_mismatch(self):
        cases = [self.case("dev-commit-zh")]
        records: list[dict] = []

        def post(_port, body):
            records.append(self.record(cases[0], body))
            return 200, self.headers(model="step5", decision="flash-simple"), json.dumps(self.response())

        _matrix, results, stats = self.run_chain(cases, "baseline", post, records)
        failed = results["results"][0]
        self.assertEqual(failed["failure_category"], "route_mismatch")
        self.assertEqual(failed["selected_model"], "step5")
        self.assertFalse(failed["route_matches_expected"])
        self.assertEqual(stats["route_mismatch_count"], 1)
        self.assertEqual(stats["all"]["actual_step5"], 1)

    def test_http_non_200_with_explicit_route_conflict_keeps_route_mismatch(self):
        cases = [self.case("dev-commit-zh")]
        records: list[dict] = []

        def post(_port, _body):
            raise self.http_error(400, {
                "content-type": "application/json",
                "x-vsr-selected-model": "step37-flash",
                "x-vsr-selected-decision": "flash-simple",
            })

        _matrix, results, stats = self.run_chain(cases, "baseline", post, records)
        failed = results["results"][0]
        self.assertEqual(failed["status"], "FAIL")
        self.assertEqual(failed["failure_category"], "route_mismatch")
        self.assertEqual(failed["selected_model"], "step37-flash")
        self.assertFalse(failed["route_matches_expected"])
        self.assertEqual(stats["route_mismatch_count"], 1)
        self.assertEqual(stats["all"]["actual_flash"], 1)

    def test_request_build_failure_and_connection_exception_are_protocol_failures(self):
        bad_case = copy.deepcopy(self.case("dev-commit-zh"))
        bad_case["case_id"] = "bad-request-build"
        bad_case["messages"] = [{"role": "user", "content": ""}]
        records: list[dict] = []

        def never_called(_port, _body):
            raise AssertionError("request build failure must not send HTTP")

        _matrix, results, stats = self.run_chain([bad_case], "baseline", never_called, records)
        failed = results["results"][0]
        self.assertEqual(failed["failure_category"], "transport_or_protocol_failure")
        self.assertIn("request_build", failed["failed_checks"])
        self.assertIsNone(failed["selected_model"])
        self.assertIsNone(failed["route_matches_expected"])
        self.assertEqual(stats["all"]["actual_other"], 1)

        connection_case = self.case("dev-commit-zh")

        def connection_error(_port, _body):
            raise ConnectionError("connection reset by peer")

        _matrix, results, stats = self.run_chain([connection_case], "baseline", connection_error, records)
        failed = results["results"][0]
        self.assertEqual(failed["failure_category"], "transport_or_protocol_failure")
        self.assertIn("http_status", failed["failed_checks"])
        self.assertIsNone(failed["selected_model"])
        self.assertIsNone(failed["route_matches_expected"])
        self.assertEqual(stats["all"]["actual_other"], 1)
        self.assertEqual(stats["route_mismatch_count"], 0)

    def test_unobserved_model_never_fabricates_transition_or_pairing(self):
        cases = [self.case("dev-commit-zh")]
        baseline_records: list[dict] = []

        def post_baseline(_port, body):
            baseline_records.append(self.record(cases[0], body))
            return 200, self.headers(model="step5", decision="step5-default"), json.dumps(self.response())

        _matrix, baseline_results, baseline_stats = self.run_chain(
            cases, "baseline", post_baseline, baseline_records, expect_failure=False,
        )
        self.assertEqual(baseline_stats["passed"], 1)
        self.assertEqual(baseline_stats["all"]["actual_step5"], 1)

        candidate_records: list[dict] = []

        def post_candidate(_port, body):
            candidate_records.append(self.record(cases[0], body, model="mock-flash"))
            return 200, self.headers(model=None, decision="flash-dev-light"), json.dumps(
                self.response(model="mock-flash"),
            )

        _matrix, candidate_results, candidate_stats = self.run_chain(
            cases, "lightweight-dev", post_candidate, candidate_records,
        )
        failed = candidate_results["results"][0]
        self.assertEqual(failed["failure_category"], "transport_or_protocol_failure")
        self.assertIsNone(failed["selected_model"])
        self.assertEqual(candidate_stats["all"]["actual_other"], 1)
        self.assertEqual(candidate_stats["all"]["actual_step5"], 0)
        self.assertEqual(candidate_stats["all"]["actual_flash"], 0)
        transitions = integration_mock.compute_policy_transitions(
            cases, baseline_results, cases, candidate_results,
        )
        self.assertEqual(transitions["status"], "NOT_RUN")
        self.assertEqual(transitions["paired_count"], 0)
        self.assertEqual(transitions["unpaired_count"], 1)
        self.assertEqual(
            transitions["unpaired"][0]["reasons"], ["candidate_actual_model_unavailable"],
        )
        self.assertEqual(set(transitions["transitions"].values()), {None})
        self.assertIsNone(transitions["baseline_flash_in_paired"])
        self.assertIsNone(transitions["candidate_flash_in_paired"])
        self.assertIsNone(transitions["net_flash_change"])


if __name__ == "__main__":
    unittest.main()
