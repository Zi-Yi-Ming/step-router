from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import acceptance_step_code as acceptance
from scripts import process_tree
from step_router import launcher, step_code


class ChildEnvTests(unittest.TestCase):
    def test_build_child_env_removes_keys_after_merge_and_keeps_base(self):
        base = {"STEP_PLAN_API_KEY": "dummy-key", "PATH": "C:/bin", "OTHER": "1"}
        before = dict(base)
        env = acceptance.build_child_env(base, {"STEP_PLAN_API_KEY": "override", "EXTRA": "2"},
                                         remove=("STEP_PLAN_API_KEY",))
        self.assertNotIn("STEP_PLAN_API_KEY", env)
        self.assertEqual(env["PATH"], "C:/bin")
        self.assertEqual(env["EXTRA"], "2")
        self.assertEqual(base, before)

    def test_controlled_base_env_strips_step_variables_and_credentials(self):
        with patch.dict(os.environ, {
            "STEP_PLAN_API_KEY": "sk-synthetic-real-looking",
            "STEP_BASE_URL": "https://example.invalid",
            "STEPCODE_CONFIG_PATH": "/tmp/other.json",
            "AI_AGENT": "other",
            "PATH": os.environ.get("PATH", ""),
        }, clear=False):
            env = acceptance.controlled_base_env(
                Path("C:/fake-home"), Path("C:/product"), 19001, Path("C:/cli/step.exe"),
            )
        for name in ("STEP_PLAN_API_KEY", "STEP_BASE_URL", "STEPCODE_CONFIG_PATH", "AI_AGENT"):
            self.assertNotIn(name, env)
        self.assertEqual(env["STEP_ROUTER_CODE_ENDPOINT"], "http://127.0.0.1:19001/v1")
        self.assertEqual(env["STEP_ROUTER_DISABLE_ENV_FILES"], "1")
        self.assertEqual(Path(env["HOME"]), Path("C:/fake-home"))
        self.assertEqual(Path(env["USERPROFILE"]), Path("C:/fake-home"))
        self.assertNotIn("sk-synthetic", json.dumps(env))
        self.assertEqual(env["NO_PROXY"], "127.0.0.1,localhost,::1")

    def test_env_files_disabled_blocks_product_and_repo_dotenv_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            repo = temp / "repo"
            product = temp / "product"
            repo.mkdir()
            product.mkdir()
            (repo / ".env").write_text("STEP_PLAN_API_KEY=repo-synthetic\n", encoding="utf-8")
            (product / ".env").write_text("STEP_PLAN_API_KEY=product-synthetic\n", encoding="utf-8")
            env = acceptance.controlled_base_env(temp / "home", product, 19001, temp / "step.exe")
            with patch.object(step_code, "ROOT", repo):
                self.assertFalse(launcher.env_files_enabled(env))
                router_env = launcher.router_environment(
                    env, product, read_env_files=launcher.env_files_enabled(env),
                )
                self.assertEqual(router_env["STEP_PLAN_API_KEY"], "")
                self.assertNotIn("synthetic", json.dumps(router_env))
                # Even if the flag were ignored, the controlled env has no key.
                self.assertNotIn("STEP_PLAN_API_KEY", env)


class PreflightTests(unittest.TestCase):
    def test_missing_cli_aborts_before_any_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "report.json"
            with patch.object(acceptance, "run_managed", side_effect=AssertionError("must not run")), \
                    patch.object(acceptance, "_start_mock", side_effect=AssertionError("must not spawn")), \
                    patch("builtins.print"):
                code = acceptance.main(["--cli", str(Path(tmp) / "missing-step.exe"), "--report", str(report_path)])
            self.assertEqual(code, 2)
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(payload["failures"])
            self.assertIn("Step Code CLI not found", payload["failures"][0])
            statuses = {check["name"]: check["status"] for check in payload["checks"]}
            self.assertTrue(all(statuses.get(name) == "skip" for name in acceptance.REQUIRED_CHECKS))

    def test_preflight_passes_with_existing_cli_and_controlled_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            cli = temp / "step.exe"
            cli.write_bytes(b"fake")
            product = temp / "product"
            env = acceptance.controlled_base_env(temp / "home", product, 19001, cli)
            self.assertEqual(acceptance.preflight(env, cli, product), [])

    def test_preflight_rejects_environment_with_key_or_enabled_env_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            cli = temp / "step.exe"
            cli.write_bytes(b"fake")
            product = temp / "product"
            env = acceptance.controlled_base_env(temp / "home", product, 19001, cli)
            env["STEP_PLAN_API_KEY"] = "dummy"
            env.pop("STEP_ROUTER_DISABLE_ENV_FILES")
            problems = acceptance.preflight(env, cli, product)
            self.assertTrue(any("STEP_PLAN_API_KEY" in problem for problem in problems))
            self.assertTrue(any("STEP_ROUTER_DISABLE_ENV_FILES" in problem for problem in problems))

    def test_preflight_rejects_product_dotenv(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            cli = temp / "step.exe"
            cli.write_bytes(b"fake")
            product = temp / "product"
            product.mkdir()
            (product / ".env").write_text("STEP_PLAN_API_KEY=synthetic\n", encoding="utf-8")
            env = acceptance.controlled_base_env(temp / "home", product, 19001, cli)
            problems = acceptance.preflight(env, cli, product)
            self.assertTrue(any(".env" in problem for problem in problems))


class ReportTests(unittest.TestCase):
    def test_report_distinguishes_statuses_and_validation_levels(self):
        report = acceptance.Report()
        report.check("a.pass", True, "ok")
        report.check("a.fail", False, "boom")
        report.skip("a.skip", "not executed")
        report.info("a.info", "note")
        payload = report.to_dict()
        statuses = {item["name"]: item["status"] for item in payload["checks"]}
        self.assertEqual(statuses, {"a.pass": "pass", "a.fail": "fail", "a.skip": "skip", "a.info": "info"})
        self.assertEqual(payload["levels"], {
            "real_cli": True, "mock_upstream": True, "direct_http": False,
            "docker": False, "interactive_tty": False, "real_step_plan": False,
        })
        self.assertEqual(report.exit_code(), 1)

    def test_unexecuted_checks_are_never_reported_as_passed(self):
        report = acceptance.Report()
        missing = report.mark_missing(("B1.help", "B2.request_model"))
        self.assertEqual(missing, ["B1.help", "B2.request_model"])
        statuses = {check.name: check.status for check in report.checks}
        self.assertEqual(statuses, {"B1.help": "skip", "B2.request_model": "skip"})
        self.assertEqual(report.exit_code(incomplete=True), 2)
        self.assertEqual(report.exit_code(incomplete=False), 0)

    def test_complete_report_with_all_checks_passes(self):
        report = acceptance.Report()
        for name in acceptance.REQUIRED_CHECKS:
            report.check(name, True)
        self.assertEqual(report.mark_missing(acceptance.REQUIRED_CHECKS), [])
        self.assertEqual(report.exit_code(incomplete=False), 0)

    def test_stop_on_failure_raises_even_outside_fail_fast_mode(self):
        report = acceptance.Report()
        with self.assertRaises(acceptance.AcceptanceFailed):
            report.stop_on_failure("stop", False, "boom")
        self.assertEqual(report.failures, ["stop: boom"])


class SessionMarkerHelperTests(unittest.TestCase):
    def test_find_session_id_by_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "sessions"
            (root / "p-abc").mkdir(parents=True)
            path = root / "p-abc" / "s.jsonl"
            path.write_text(
                json.dumps({"type": "session", "id": "session-xyz", "cwd": "C:/x"}) + "\n"
                + json.dumps({"type": "message", "message": {"role": "user", "content": "R1_MARKER"}}) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(acceptance.find_session_id_by_marker(root, "R1_MARKER"), "session-xyz")
            self.assertIsNone(acceptance.find_session_id_by_marker(root, "OTHER"))
            self.assertIsNone(acceptance.find_session_id_by_marker(Path(tmp) / "missing", "R1_MARKER"))


class FakeProcess:
    def __init__(self, *, timeout_once: bool = False) -> None:
        self.terminated = False
        self.killed = False
        self.timeout_once = timeout_once
        self.wait_timeouts: list[float | None] = []

    def poll(self):
        return None

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True

    def wait(self, timeout=None):
        self.wait_timeouts.append(timeout)
        if self.timeout_once and len(self.wait_timeouts) == 1:
            raise subprocess.TimeoutExpired("mock", timeout)
        return 0

    def close(self):
        self.terminated = True
        try:
            returncode = self.wait(acceptance.CLEANUP_TIMEOUT)
        except subprocess.TimeoutExpired:
            self.killed = True
            returncode = self.wait(acceptance.CLEANUP_TIMEOUT)
        return process_tree.ManagedProcessResult(returncode, "", "")


class FakeAcceptanceCLI:
    def __init__(self, *, models: str | None = None, fail_b2: bool = False,
                 wrong_b2_path: bool = False, extra_b2_request: bool = False,
                 wrong_b2_model: bool = False, wrong_b3_history: bool = False,
                 help_request: bool = False, timeout_b2: bool = False,
                 cleanup_error_b2: bool = False, stats_accepted_delta: int = 0,
                 stats_rejected: int = 0) -> None:
        self.models = models or "\n".join((
            "   model                    context  max-out  thinking  images",
            "step-router-local  step-3.7-flash-explicit  128K     16.4K    yes       no",
            "step-router-local  step-5-explicit          128K     16.4K    yes       no",
            "step-router-local  step-router              128K     16.4K    yes       no",
        ))
        self.fail_b2 = fail_b2
        self.wrong_b2_path = wrong_b2_path
        self.extra_b2_request = extra_b2_request
        self.wrong_b2_model = wrong_b2_model
        self.wrong_b3_history = wrong_b3_history
        self.help_request = help_request
        self.timeout_b2 = timeout_b2
        self.cleanup_error_b2 = cleanup_error_b2
        self.stats_accepted_delta = stats_accepted_delta
        self.stats_rejected = stats_rejected
        self.commands: list[list[str]] = []
        self.envs: list[dict[str, str]] = []
        self.history: list[str] = []
        self.history_by_cwd: dict[str, list[str]] = {}
        self.record_path: Path | None = None
        self.accepted_requests = 0

    def start_mock(self, temp: Path, _report: acceptance.Report):
        self.record_path = temp / "mock.jsonl"
        self.record_path.write_text("", encoding="utf-8")
        return FakeProcess(), 19001, self.record_path

    def _record(self, prompt: str, *, path: str = "/v1/messages", model: str = "step-router",
                messages: list[dict] | None = None) -> None:
        assert self.record_path is not None
        response_model = "mock-flash" if model == "step-3.7-flash-explicit" else "mock-step-5"
        row = {
            "path": path,
            "model": model,
            "response_model": response_model,
            "body": {"messages": messages or [{"role": "user", "content": prompt}]},
        }
        with self.record_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        self.accepted_requests += 1

    def stats(self, _mock_port: int | None = None) -> dict:
        return {
            "enforcement": "hard",
            "hard_limit": acceptance.DEFAULT_MAX_REQUESTS,
            "accepted_requests": self.accepted_requests + self.stats_accepted_delta,
            "rejected_requests": self.stats_rejected,
        }

    @staticmethod
    def _completed(command, returncode: int, stdout: str = "", stderr: str = ""):
        return process_tree.ManagedProcessResult(returncode, stdout, stderr)

    def _requested_model(self, sr_args: list[str], prompt: str, cwd: str) -> str:
        if "--model" in sr_args:
            return {
                "auto": "step-router",
                "step5": "step-5-explicit",
                "flash": "step-3.7-flash-explicit",
            }[sr_args[sr_args.index("--model") + 1]]
        if "R1_B4_AFTER" in prompt:
            return "step-3.7-flash-explicit"
        if "R1_B6_AFTER" in prompt:
            return "step-5-explicit"
        if "R1_B8_DASH_CONTINUE" in prompt:
            return "step-5-explicit"
        if "R1_B8_NESTED_CONTINUE" in prompt:
            return "step-3.7-flash-explicit"
        return "step-router"

    def __call__(self, command, **kwargs):
        command = list(command)
        self.commands.append(command)
        self.envs.append(dict(kwargs.get("env") or {}))
        if "--version" in command:
            return self._completed(command, 0, "9.9.9\n")
        if "--list-models" in command:
            return self._completed(command, 0, self.models)
        sr_args = command[2:] if len(command) >= 2 else []
        if sr_args[:1] == ["--help"]:
            if self.help_request:
                self._record("unexpected help request")
            return self._completed(command, 0, "Step Router launcher (sr)\n")
        if sr_args[:1] == ["doctor"]:
            return self._completed(command, 0, '{"ready": true, "blockers": []}')
        if sr_args[:2] == ["--session", "./outside.jsonl"]:
            return self._completed(command, 2, "", "--session accepts a session id, not a file path")
        prompt = next((arg for arg in sr_args if "[MOCK_" in arg), "")
        if not prompt:
            return self._completed(command, 0)
        if self.fail_b2 and "R1_B2_MARKER" in prompt:
            return self._completed(command, 7, "", "synthetic failure")
        if self.timeout_b2 and "R1_B2_MARKER" in prompt:
            return process_tree.ManagedProcessResult(
                None, "", "synthetic timeout", timed_out=True,
                cleanup_error="synthetic cleanup failure" if self.cleanup_error_b2 else "",
            )
        if self.wrong_b3_history and "R1_B3_FOLLOWUP" in prompt:
            self._record(prompt)
            return self._completed(command, 0, "mock output")
        cwd = str(kwargs.get("cwd") or "")
        history = self.history_by_cwd.setdefault(cwd, [])
        history.append(prompt)
        if "R1_B2_MARKER" in prompt:
            product_home = Path(self.envs[-1]["STEP_ROUTER_HOME"])
            paths = step_code.product_paths(product_home)
            session_dir = step_code.session_dir_for_cwd(paths, Path(cwd))
            session_dir.mkdir(parents=True, exist_ok=True)
            header = {"type": "session", "id": "session-auto", "cwd": cwd}
            user = {"type": "message", "message": {"role": "user", "content": prompt}}
            (session_dir / "auto.jsonl").write_text(
                json.dumps(header) + "\n" + json.dumps(user) + "\n", encoding="utf-8",
            )
        count = 2 if self.extra_b2_request and "R1_B2_MARKER" in prompt else 1
        if "[MOCK_TOOL]" in prompt:
            self._record(prompt)
            self._record(
                prompt,
                messages=[
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": [{"type": "tool_use", "id": "call_mock_1"}]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_mock_1", "is_error": True}]},
                ],
            )
            return self._completed(command, 0, "mock tool result received")
        prompt_history = " ".join(history)
        if "--session" in sr_args:
            prompt_history = "R1_B2_MARKER R1_B3_FOLLOWUP R1_B7_SESSION"
        requested_model = self._requested_model(sr_args, prompt, cwd)
        for _ in range(count):
            self._record(
                prompt_history,
                path="/v1/chat/completions" if self.wrong_b2_path and "R1_B2_MARKER" in prompt else "/v1/messages",
                model="step-router-v2" if self.wrong_b2_model and "R1_B2_MARKER" in prompt else requested_model,
            )
        return self._completed(command, 0, "mock output")


class AcceptanceOrchestrationTests(unittest.TestCase):
    def run_fake(self, temp: Path, fake: FakeAcceptanceCLI, *extra_args: str):
        cli = temp / "step.exe"
        cli.write_bytes(b"fake")
        report_path = temp / "report.json"
        with patch.object(acceptance, "_start_mock", side_effect=fake.start_mock), \
                patch.object(acceptance, "run_managed", side_effect=fake), \
                patch.object(acceptance, "_read_mock_stats", side_effect=fake.stats), \
                patch("builtins.print"):
            code = acceptance.main(["--cli", str(cli), "--report", str(report_path), *extra_args])
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        return code, payload, fake

    def test_failed_real_case_stops_later_cases_and_marks_them_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, payload, fake = self.run_fake(Path(tmp), FakeAcceptanceCLI(fail_b2=True))
            print_prompts = [arg for command in fake.commands for arg in command if "R1_B" in arg]
            self.assertEqual(code, 1)
            self.assertFalse(any("R1_B3_FOLLOWUP" in arg for arg in print_prompts))
            self.assertTrue(any(check["name"] == "B2.exit" and check["status"] == "fail" for check in payload["checks"]))
            skipped = {check["name"] for check in payload["checks"] if check["status"] == "skip"}
            self.assertIn("B3.request_model", skipped)
            self.assertIn("B10.final_output", skipped)
            self.assertTrue(all("STEP_PLAN_API_KEY" not in env for env in fake.envs))

    def test_zero_cli_budget_prevents_version_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, payload, fake = self.run_fake(Path(tmp), FakeAcceptanceCLI(), "--max-cli", "0")
            self.assertEqual(code, 1)
            self.assertEqual(fake.commands, [])
            self.assertTrue(any(check["name"] == "budget" for check in payload["checks"]))

    def test_model_discovery_requires_exact_provider_model_entries(self):
        models = "\n".join((
            "step-router-local/step-router-v2",
            "step-router-local/step-5-explicit",
            "step-router-local/step-3.7-flash-explicit",
        ))
        with tempfile.TemporaryDirectory() as tmp:
            code, payload, fake = self.run_fake(Path(tmp), FakeAcceptanceCLI(models=models))
            self.assertEqual(code, 1)
            self.assertFalse(any("R1_B2_MARKER" in arg for command in fake.commands for arg in command))
            self.assertTrue(any(check["name"] == "B1.models" and check["status"] == "fail" for check in payload["checks"]))

    def test_model_discovery_accepts_real_columnar_output_without_substring_matches(self):
        output = "\n".join((
            "   model                    context  max-out  thinking  images",
            "step-router-local  step-3.7-flash-explicit  128K     16.4K    yes       no",
            "step-router-local  step-5-explicit          128K     16.4K    yes       no",
            "step-router-local  step-router-v2          128K     16.4K    yes       no",
        ))
        entries = acceptance.parse_model_entries(output)
        self.assertIn(("step-router-local", "step-5-explicit"), entries)
        self.assertNotIn(("step-router-local", "step-router"), entries)

    def test_complete_fake_matrix_executes_every_required_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, payload, _fake = self.run_fake(Path(tmp), FakeAcceptanceCLI())
            self.assertEqual(code, 0, json.dumps(payload["failures"], ensure_ascii=False))
            statuses = {check["name"]: check["status"] for check in payload["checks"]}
            for name in acceptance.REQUIRED_CHECKS:
                self.assertEqual(statuses.get(name), "pass", name)
            self.assertEqual(statuses.get("mock.stats"), "pass")
            self.assertEqual(statuses.get("mock.exit"), "pass")
            self.assertEqual(statuses.get("mock.cleanup"), "pass")
            self.assertEqual(payload["metadata"]["mock_stats"]["accepted_requests"], 17)
            self.assertEqual(payload["metadata"]["mock_stats"]["rejected_requests"], 0)

    def test_timeout_and_cleanup_failure_stop_before_next_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, payload, fake = self.run_fake(
                Path(tmp), FakeAcceptanceCLI(timeout_b2=True, cleanup_error_b2=True),
            )
            self.assertEqual(code, 1)
            self.assertFalse(any("R1_B3_FOLLOWUP" in arg for command in fake.commands for arg in command))
            checks = {check["name"]: check for check in payload["checks"]}
            self.assertEqual(checks["B2.exit"]["status"], "fail")
            self.assertEqual(checks["B2.cleanup"]["status"], "fail")
            process_result = payload["metadata"]["process_results"]["B2"]
            self.assertTrue(process_result["timed_out"])
            self.assertEqual(process_result["cleanup_error"], "synthetic cleanup failure")

    def test_mock_stats_mismatch_fails_acceptance(self):
        for fake in (
            FakeAcceptanceCLI(stats_accepted_delta=1),
            FakeAcceptanceCLI(stats_rejected=1),
        ):
            with self.subTest(stats=fake.stats()), tempfile.TemporaryDirectory() as tmp:
                code, payload, _fake = self.run_fake(Path(tmp), fake)
                self.assertEqual(code, 1)
                checks = {check["name"]: check for check in payload["checks"]}
                self.assertEqual(checks["mock.stats"]["status"], "fail")
                self.assertEqual(checks["mock.cleanup"]["status"], "pass")

    def test_wrong_path_stops_before_next_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, payload, fake = self.run_fake(Path(tmp), FakeAcceptanceCLI(wrong_b2_path=True))
            self.assertEqual(code, 1)
            self.assertFalse(any("R1_B3_FOLLOWUP" in arg for command in fake.commands for arg in command))
            self.assertTrue(any(check["name"] == "B2.paths" and check["status"] == "fail" for check in payload["checks"]))

    def test_extra_request_stops_before_next_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, payload, fake = self.run_fake(Path(tmp), FakeAcceptanceCLI(extra_b2_request=True))
            self.assertEqual(code, 1)
            self.assertFalse(any("R1_B3_FOLLOWUP" in arg for command in fake.commands for arg in command))
            self.assertTrue(any(check["name"] == "B2.request_count" and check["status"] == "fail" for check in payload["checks"]))

    def test_wrong_model_stops_before_next_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, payload, fake = self.run_fake(Path(tmp), FakeAcceptanceCLI(wrong_b2_model=True))
            self.assertEqual(code, 1)
            self.assertFalse(any("R1_B3_FOLLOWUP" in arg for command in fake.commands for arg in command))
            self.assertTrue(any(check["name"] == "B2.request_model" and check["status"] == "fail" for check in payload["checks"]))

    def test_missing_history_stops_before_next_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, payload, fake = self.run_fake(Path(tmp), FakeAcceptanceCLI(wrong_b3_history=True))
            self.assertEqual(code, 1)
            self.assertFalse(any("R1_B4_OVERRIDE" in arg for command in fake.commands for arg in command))
            self.assertTrue(any(check["name"] == "B3.history" and check["status"] == "fail" for check in payload["checks"]))

    def test_non_inference_command_rejects_model_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, payload, fake = self.run_fake(Path(tmp), FakeAcceptanceCLI(help_request=True))
            self.assertEqual(code, 1)
            self.assertFalse(any("--list-models" in command for command in fake.commands))
            self.assertTrue(any(check["name"] == "B1.help.request_count" and check["status"] == "fail" for check in payload["checks"]))

    def test_cleanup_kill_wait_is_bounded_and_failure_report_survives(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            cli = temp / "step.exe"
            cli.write_bytes(b"fake")
            report_path = temp / "report.json"
            process = FakeProcess(timeout_once=True)
            with patch.object(acceptance, "_start_mock", return_value=(process, 19001, temp / "mock.jsonl")), \
                    patch.object(acceptance, "run_managed", side_effect=AssertionError("must not run")), \
                    patch.object(acceptance, "_read_mock_stats", return_value={
                        "accepted_requests": 0, "rejected_requests": 0,
                    }), \
                    patch("builtins.print"):
                code = acceptance.main(["--cli", str(cli), "--report", str(report_path), "--max-cli", "0"])
            self.assertEqual(code, 1)
            self.assertTrue(process.terminated)
            self.assertTrue(process.killed)
            self.assertGreaterEqual(len(process.wait_timeouts), 2)
            self.assertIsNotNone(process.wait_timeouts[-1])
            self.assertTrue(json.loads(report_path.read_text(encoding="utf-8"))["failures"])

    def test_existing_failure_report_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            report_path = temp / "report.json"
            evidence = b'{"failures": ["original evidence"]}\n'
            report_path.write_bytes(evidence)
            with patch.object(acceptance, "run_managed", side_effect=AssertionError("must not run")), \
                    patch.object(acceptance, "_start_mock", side_effect=AssertionError("must not spawn")), \
                    patch("builtins.print"):
                code = acceptance.main(["--cli", str(temp / "missing-step.exe"), "--report", str(report_path)])
            self.assertEqual(code, 2)
            self.assertEqual(report_path.read_bytes(), evidence)
            alternatives = [path for path in temp.glob("report*.json") if path != report_path]
            self.assertEqual(len(alternatives), 1)
            payload = json.loads(alternatives[0].read_text(encoding="utf-8"))
            self.assertTrue(payload["run_id"])
            self.assertTrue(payload["failures"])

    def test_mock_start_exception_still_cleans_up_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            (temp / "mock.port").mkdir()
            process = FakeProcess()
            with patch("scripts.process_tree.start_managed_process", return_value=process):
                with self.assertRaises(OSError):
                    acceptance._start_mock(temp, acceptance.Report())
            self.assertTrue(process.terminated)


if __name__ == "__main__":
    unittest.main()
