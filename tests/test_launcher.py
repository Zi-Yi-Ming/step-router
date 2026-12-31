from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from step_router import launcher, service, step_code
from step_router.launcher import LauncherOptions, UsageError, parse_args


REPO = Path(__file__).resolve().parents[1]


class ArgumentParsingTests(unittest.TestCase):
    def test_default_is_a_new_auto_session(self):
        options = parse_args([])
        self.assertEqual(options.command, "launch")
        self.assertIsNone(options.model)
        self.assertFalse(options.continue_session)
        self.assertFalse(options.resume)
        self.assertIsNone(options.session)
        self.assertEqual(options.passthrough, [])

    def test_model_aliases_map_to_router_model_ids(self):
        for value, expected in (
            ("auto", "step-router"),
            ("step5", "step-5-explicit"),
            ("flash", "step-3.7-flash-explicit"),
            ("AUTO", "step-router"),
            ("step-5-explicit", "step-5-explicit"),
        ):
            with self.subTest(value=value):
                self.assertEqual(parse_args(["--model", value]).model, expected)
                self.assertEqual(parse_args([f"--model={value}"]).model, expected)

    def test_unknown_model_is_rejected_before_launch(self):
        for value in ("step-5", "gpt-4o", "", "step/step-5"):
            with self.subTest(value=value), self.assertRaises(UsageError) as raised:
                parse_args(["--model", value])
            self.assertIn("auto, step5, or flash", str(raised.exception))
        with self.assertRaises(UsageError):
            parse_args(["--model"])

    def test_session_flags(self):
        self.assertTrue(parse_args(["-c"]).continue_session)
        self.assertTrue(parse_args(["--continue"]).continue_session)
        self.assertTrue(parse_args(["-r"]).resume)
        self.assertTrue(parse_args(["--resume"]).resume)
        self.assertEqual(parse_args(["--session", "abc"]).session, "abc")
        self.assertEqual(parse_args(["--session=abc"]).session, "abc")
        self.assertEqual(parse_args(["--session", "01a2c717-3c82-78da-a9ce-73363f2d1c34"]).session,
                         "01a2c717-3c82-78da-a9ce-73363f2d1c34")
        with self.assertRaises(UsageError):
            parse_args(["--session"])
        for value in ("", "  ", "some/path.jsonl", "C:\\sessions\\x.jsonl", "bad id", "-leading"):
            with self.subTest(value=value), self.assertRaises(UsageError):
                parse_args(["--session", value])
        with self.assertRaises(UsageError):
            parse_args(["--session", ""])
        with self.assertRaises(UsageError):
            parse_args(["--resume=abc"])
        with self.assertRaises(UsageError):
            parse_args(["-r", "abc"])
        with self.assertRaises(UsageError):
            parse_args(["--resume", "abc"])

    def test_multiple_session_selectors_are_rejected(self):
        for argv in (["-c", "-r"], ["-c", "--session", "x"], ["-r", "--session=x"]):
            with self.subTest(argv=argv), self.assertRaises(UsageError) as raised:
                parse_args(argv)
            self.assertIn("only one of", str(raised.exception))

    def test_options_that_would_bypass_the_router_are_rejected(self):
        for argv in (
            ["--provider", "step"],
            ["--provider=step"],
            ["--api-key", "secret"],
            ["--api-key=secret"],
            ["--models", "step/*"],
            ["--models=step/*"],
            ["--session-dir", "/tmp/sessions"],
            ["--session-dir=/tmp/sessions"],
            ["--fork", "abc"],
            ["--fork=abc"],
            ["--session-file", "abc"],
            ["--session-file=abc"],
            ["--print", "hi", "--provider=step"],
        ):
            with self.subTest(argv=argv), self.assertRaises(UsageError) as raised:
                parse_args(argv)
            self.assertIn("not supported by sr", str(raised.exception))

    def test_passthrough_preserves_other_cli_arguments(self):
        options = parse_args(["--print", "hello", "--name", "demo", "--thinking", "high"])
        self.assertEqual(options.passthrough, ["--print", "hello", "--name", "demo", "--thinking", "high"])
        options = parse_args(["-c", "-p", "continue please"])
        self.assertTrue(options.continue_session)
        self.assertEqual(options.passthrough, ["-p", "continue please"])
        options = parse_args(["--", "--provider", "step"])
        self.assertEqual(options.passthrough, ["--", "--provider", "step"])
        self.assertIsNone(options.model)

    def test_help_and_subcommands(self):
        self.assertEqual(parse_args(["--help"]).command, "help")
        self.assertEqual(parse_args(["-h"]).command, "help")
        self.assertEqual(parse_args(["doctor"]).command, "doctor")
        self.assertTrue(parse_args(["doctor", "--json"]).json)
        self.assertEqual(parse_args(["stop"]).command, "stop")
        with self.assertRaises(UsageError):
            parse_args(["doctor", "--unknown"])
        with self.assertRaises(UsageError):
            parse_args(["stop", "--force"])

    def test_help_text_is_available_without_cli_docker_or_key(self):
        env = {"PATH": "", "HOME": "/nonexistent", "USERPROFILE": "/nonexistent"}
        with patch.dict(os.environ, env, clear=True), \
                patch("subprocess.run", side_effect=AssertionError("help must not run commands")), \
                contextlib.redirect_stdout(_io()) as stdout:
            code = launcher.main(["--help"])
        self.assertEqual(code, 0)
        self.assertIn("Step Router launcher (sr)", stdout.getvalue())


class CliArgumentContractTests(unittest.TestCase):
    def test_new_session_does_not_pass_an_implicit_model_flag(self):
        args = step_code.build_cli_args()
        self.assertEqual(args, [])
        self.assertEqual(step_code.build_cli_args(passthrough=["-p", "hi"]), ["-p", "hi"])

    def test_restore_does_not_inject_a_default_model(self):
        self.assertEqual(step_code.build_cli_args(continue_session=True), ["--continue"])
        self.assertEqual(step_code.build_cli_args(resume=True), ["--resume"])
        self.assertEqual(
            step_code.build_cli_args(resume=True, passthrough=["--name", "demo"]),
            ["--name", "demo", "--resume"],
        )
        self.assertEqual(
            step_code.build_cli_args(resume=True, passthrough=["hello"]),
            ["hello", "--resume"],
        )
        self.assertEqual(step_code.build_cli_args(session="abc"), ["--session", "abc"])
        self.assertEqual(
            step_code.build_cli_args(continue_session=True, passthrough=["-p", "again"]),
            ["--continue", "-p", "again"],
        )

    def test_launcher_resolves_saved_model_only_for_restores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            project.mkdir()
            env = {
                "PATH": os.environ.get("PATH", ""),
                "STEP_ROUTER_HOME": str(root / "home"),
                "STEP_PLAN_API_KEY": "sk-synthetic-test-key",
                "STEP5_MODEL_ID": "mock-step-5",
                "STEP37_FLASH_MODEL_ID": "mock-flash",
            }
            paths = step_code.product_paths(root / "home")
            session_dir = step_code.session_dir_for_cwd(paths, project)
            session_dir.mkdir(parents=True)
            (session_dir / "s1.jsonl").write_text(
                json.dumps({"type": "session", "id": "session-one", "cwd": str(project)}) + "\n"
                + json.dumps({"type": "model_change", "id": "e1", "parentId": None,
                              "provider": "step-router-local",
                              "modelId": "step-5-explicit", "timestamp": "2026-01-01T00:00:01.000Z"}) + "\n"
                + json.dumps({"type": "message", "id": "e2", "parentId": "e1",
                              "timestamp": "2026-01-01T00:00:02.000Z",
                              "message": {"role": "assistant", "provider": "step-router-local",
                                          "model": "mock-step-5", "stopReason": "stop"}}) + "\n",
                encoding="utf-8",
            )
            captured = {}

            def fake_run(cli_path, args, cli_env, cwd):
                captured["args"] = args
                captured["env"] = cli_env
                return 0

            with patch.object(step_code, "ROOT", root / "repo"), \
                    patch.object(step_code, "find_step_cli", return_value="/fake/step.exe"), \
                    patch.object(service, "ensure_service", return_value=service.ServiceEndpoint("http://127.0.0.1:8899/v1", None)), \
                    patch.object(step_code, "run_step_cli", side_effect=fake_run), \
                    contextlib.chdir(project):
                self.assertEqual(launcher.run_launch(parse_args(["-c", "-p", "again"]), env), 0)
                self.assertEqual(
                    captured["args"],
                    ["--model", "step-5-explicit", "--session", "session-one", "-p", "again"],
                )
                self.assertEqual(launcher.run_launch(parse_args(["--session", "session-one"]), env), 0)
                self.assertEqual(captured["args"], ["--model", "step-5-explicit", "--session", "session-one"])
                self.assertEqual(launcher.run_launch(parse_args(["-c", "--model", "flash"]), env), 0)
                self.assertEqual(
                    captured["args"], ["--model", "step-3.7-flash-explicit", "--session", "session-one"],
                )
                self.assertEqual(launcher.run_launch(parse_args(["-r"]), env), 0)
                self.assertEqual(captured["args"], ["--resume"])
                self.assertEqual(
                    Path(captured["env"]["STEP_CODING_AGENT_SESSION_DIR"]), session_dir.resolve(),
                )

    def test_session_prefix_is_resolved_to_full_id_and_unknown_session_fails_before_router(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            project.mkdir()
            env = {
                "PATH": os.environ.get("PATH", ""),
                "STEP_ROUTER_HOME": str(root / "home"),
                "STEP_PLAN_API_KEY": "sk-synthetic-test-key",
            }
            paths = step_code.product_paths(root / "home")
            session_dir = step_code.session_dir_for_cwd(paths, project)
            session_dir.mkdir(parents=True)
            (session_dir / "s1.jsonl").write_text(
                json.dumps({"type": "session", "id": "session-one-abc", "cwd": str(project)}) + "\n"
                + json.dumps({"type": "model_change", "id": "e1", "parentId": None,
                              "provider": "step-router-local",
                              "modelId": "step-3.7-flash-explicit", "timestamp": "2026-01-01T00:00:01.000Z"}) + "\n",
                encoding="utf-8",
            )
            captured = {}

            def fake_run(cli_path, args, cli_env, cwd):
                captured["args"] = args
                return 0

            with patch.object(step_code, "ROOT", root / "repo"), \
                    patch.object(step_code, "find_step_cli", return_value="/fake/step.exe"), \
                    patch.object(service, "ensure_service", return_value=service.ServiceEndpoint("http://127.0.0.1:8899/v1", None)) as ensure, \
                    patch.object(step_code, "run_step_cli", side_effect=fake_run), \
                    contextlib.chdir(project):
                self.assertEqual(launcher.run_launch(parse_args(["--session", "session-o"]), env), 0)
                self.assertEqual(
                    captured["args"],
                    ["--model", "step-3.7-flash-explicit", "--session", "session-one-abc"],
                )
                ensure.reset_mock()
                with contextlib.redirect_stderr(_io()) as stderr:
                    code = launcher.run_launch(parse_args(["--session", "missing-session"]), env)
                self.assertEqual(code, 2)
                self.assertIn("no Step Router session", stderr.getvalue())
                ensure.assert_not_called()
            # Ambiguous prefix is rejected before any router operation.
            (session_dir / "s2.jsonl").write_text(
                json.dumps({"type": "session", "id": "session-two-abc", "cwd": str(project)}) + "\n"
                + json.dumps({"type": "model_change", "id": "e1", "parentId": None,
                              "provider": "step-router-local",
                              "modelId": "step-5-explicit", "timestamp": "2026-01-01T00:00:01.000Z"}) + "\n",
                encoding="utf-8",
            )
            with patch.object(step_code, "ROOT", root / "repo"), \
                    patch.object(step_code, "find_step_cli", return_value="/fake/step.exe"), \
                    patch.object(service, "ensure_service", side_effect=AssertionError("must not start router")), \
                    contextlib.chdir(project), contextlib.redirect_stderr(_io()) as stderr:
                code = launcher.run_launch(parse_args(["--session", "session"]), env)
            self.assertEqual(code, 2)
            self.assertIn("ambiguous", stderr.getvalue())

    def test_explicit_model_choice_is_recorded_only_after_a_completed_turn(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            project.mkdir()
            env = {
                "PATH": os.environ.get("PATH", ""),
                "STEP_ROUTER_HOME": str(root / "home"),
                "STEP_PLAN_API_KEY": "sk-synthetic-test-key",
                "STEP5_MODEL_ID": "mock-step-5",
                "STEP37_FLASH_MODEL_ID": "mock-flash",
            }
            paths = step_code.product_paths(root / "home")
            session_dir = step_code.session_dir_for_cwd(paths, project)
            session_dir.mkdir(parents=True)
            session = session_dir / "s1.jsonl"
            session.write_text(
                json.dumps({"type": "session", "id": "session-one", "cwd": str(project)}) + "\n"
                + json.dumps({"type": "model_change", "id": "e1", "parentId": None,
                              "provider": "step-router-local",
                              "modelId": "step-router", "timestamp": "2026-01-01T00:00:01.000Z"}) + "\n",
                encoding="utf-8",
            )

            def run_with_append(entry: dict | None):
                def fake_run(cli_path, args, cli_env, cwd):
                    if entry is not None:
                        with session.open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(entry) + "\n")
                    return 0
                return fake_run

            def launch(fake_run):
                with patch.object(step_code, "ROOT", root / "repo"), \
                        patch.object(step_code, "find_step_cli", return_value="/fake/step.exe"), \
                        patch.object(service, "ensure_service", return_value=service.ServiceEndpoint("http://127.0.0.1:8899/v1", None)), \
                        patch.object(step_code, "run_step_cli", side_effect=fake_run), \
                        contextlib.chdir(project):
                    return launcher.run_launch(parse_args(["-c", "--model", "flash"]), env)

            # No assistant message appended: no preference recorded.
            self.assertEqual(launch(run_with_append(None)), 0)
            self.assertIsNone(step_code.load_session_preference(paths, project, "session-one"))
            # Error/aborted assistant message: still no preference recorded.
            error_entry = {"type": "message", "timestamp": "2026-01-01T00:00:03.000Z",
                           "id": "e2", "parentId": "e1",
                           "message": {"role": "assistant", "provider": "step-router-local",
                                       "model": "mock-flash", "stopReason": "error", "errorMessage": "boom"}}
            self.assertEqual(launch(run_with_append(error_entry)), 0)
            self.assertIsNone(step_code.load_session_preference(paths, project, "session-one"))
            # Completed assistant turn: preference recorded.
            ok_entry = {"type": "message", "timestamp": "2026-01-01T00:00:04.000Z",
                        "id": "e3", "parentId": "e1",
                        "message": {"role": "assistant", "provider": "step-router-local",
                                    "model": "mock-flash", "stopReason": "stop"}}
            self.assertEqual(launch(run_with_append(ok_entry)), 0)
            preference = step_code.load_session_preference(paths, project, "session-one")
            self.assertIsNotNone(preference)
            self.assertEqual(preference[0], "step-3.7-flash-explicit")

    def test_explicit_model_is_passed_with_restore(self):
        self.assertEqual(
            step_code.build_cli_args(model="step-3.7-flash-explicit", continue_session=True),
            ["--model", "step-3.7-flash-explicit", "--continue"],
        )
        self.assertEqual(
            step_code.build_cli_args(model="step-5-explicit", session="abc"),
            ["--model", "step-5-explicit", "--session", "abc"],
        )

    def test_launcher_maps_sr_flags_to_cli_arguments(self):
        options = parse_args(["-c", "--model", "flash", "-p", "follow up"])
        args = step_code.build_cli_args(
            model=options.model,
            continue_session=options.continue_session,
            resume=options.resume,
            session=options.session,
            passthrough=options.passthrough,
        )
        self.assertEqual(args, ["--model", "step-3.7-flash-explicit", "--continue", "-p", "follow up"])


class LaunchFlowTests(unittest.TestCase):
    def _env(self, root: Path) -> dict[str, str]:
        return {
            "PATH": os.environ.get("PATH", ""),
            "STEP_ROUTER_HOME": str(root / "home"),
            "STEP_PLAN_API_KEY": "sk-synthetic-test-key",
        }

    def test_launch_preserves_cwd_environment_and_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "项目 with space"
            project.mkdir()
            env = self._env(root)
            captured = {}

            def fake_run(cli_path, args, cli_env, cwd):
                captured.update(cli_path=cli_path, args=args, env=cli_env, cwd=cwd)
                return 7

            with patch.object(step_code, "ROOT", root / "repo"), \
                    patch.object(step_code, "find_step_cli", return_value="/fake/step.exe"), \
                    patch.object(service, "ensure_service", return_value=service.ServiceEndpoint("http://127.0.0.1:8899/v1", "a" * 64)) as ensure, \
                    patch.object(step_code, "run_step_cli", side_effect=fake_run), \
                    contextlib.chdir(project):
                code = launcher.run_launch(parse_args(["--model", "step5", "-p", "hello"]), env)

            self.assertEqual(code, 7)
            self.assertEqual(captured["cwd"], project)
            self.assertEqual(captured["cli_path"], "/fake/step.exe")
            self.assertEqual(captured["args"], ["--model", "step-5-explicit", "-p", "hello"])
            self.assertEqual(captured["env"]["STEP_PROVIDER"], "step-router-local")
            self.assertEqual(captured["env"]["STEP_MODEL"], "step-router")
            self.assertNotIn("STEP_PLAN_API_KEY", captured["env"])
            self.assertNotIn("sk-synthetic-test-key", json.dumps(captured["env"]))
            ensure.assert_called_once()
            self.assertEqual(ensure.call_args.kwargs.get("endpoint_override"), None)

    def test_launch_does_not_mutate_parent_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            project.mkdir()
            env = self._env(root)
            before = dict(env)
            with patch.object(step_code, "ROOT", root / "repo"), \
                    patch.object(step_code, "find_step_cli", return_value="/fake/step.exe"), \
                    patch.object(service, "ensure_service", return_value=service.ServiceEndpoint("http://127.0.0.1:8899/v1", None)), \
                    patch.object(step_code, "run_step_cli", return_value=0), \
                    contextlib.chdir(project):
                self.assertEqual(launcher.run_launch(parse_args([]), env), 0)
            self.assertEqual(env, before)

    def test_negative_exit_code_is_normalized(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            project.mkdir()
            env = self._env(root)
            with patch.object(step_code, "ROOT", root / "repo"), \
                    patch.object(step_code, "find_step_cli", return_value="/fake/step.exe"), \
                    patch.object(service, "ensure_service", return_value=service.ServiceEndpoint("http://127.0.0.1:8899/v1", None)), \
                    patch.object(step_code, "run_step_cli", return_value=-2), \
                    contextlib.chdir(project):
                self.assertEqual(launcher.run_launch(parse_args([]), env), 130)

    def test_missing_cli_reports_actionable_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            project.mkdir()
            env = self._env(root)
            with patch.object(step_code, "ROOT", root / "repo"), \
                    patch.object(step_code, "find_step_cli", return_value=None), \
                    patch.object(service, "ensure_service", side_effect=AssertionError("must not start router")), \
                    contextlib.chdir(project), \
                    contextlib.redirect_stderr(_io()) as stderr:
                code = launcher.run_launch(parse_args([]), env)
            self.assertEqual(code, 2)
            self.assertIn("Step Code CLI", stderr.getvalue())
            self.assertIn("STEP_ROUTER_STEP_CLI", stderr.getvalue())

    def test_service_error_exit_code_is_forwarded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            project.mkdir()
            env = self._env(root)
            with patch.object(step_code, "ROOT", root / "repo"), \
                    patch.object(step_code, "find_step_cli", return_value="/fake/step.exe"), \
                    patch.object(service, "ensure_service", side_effect=service.ServiceError("credential missing", 2)), \
                    patch.object(step_code, "run_step_cli", side_effect=AssertionError("must not launch CLI")), \
                    contextlib.chdir(project), \
                    contextlib.redirect_stderr(_io()) as stderr:
                code = launcher.run_launch(parse_args([]), env)
            self.assertEqual(code, 2)
            self.assertIn("credential missing", stderr.getvalue())

    def test_invalid_endpoint_override_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = self._env(root)
            env[step_code.ENDPOINT_ENV] = "https://example.com/v1"
            with patch.object(step_code, "ROOT", root / "repo"), \
                    patch.object(step_code, "find_step_cli", return_value="/fake/step.exe"), \
                    contextlib.redirect_stderr(_io()) as stderr:
                code = launcher.run_launch(parse_args([]), env)
            self.assertEqual(code, 2)
            self.assertIn("loopback", stderr.getvalue())

    def test_loopback_endpoint_override_is_used_for_config_and_service(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            project.mkdir()
            env = self._env(root)
            env[step_code.ENDPOINT_ENV] = "http://127.0.0.1:19001/v1"
            captured = {}

            def fake_run(cli, args, cli_env, cwd):
                captured["env"] = cli_env
                return 0

            with patch.object(step_code, "ROOT", root / "repo"), \
                    patch.object(step_code, "find_step_cli", return_value="/fake/step.exe"), \
                    patch.object(service, "ensure_service", return_value=service.ServiceEndpoint("http://127.0.0.1:19001/v1", None)) as ensure, \
                    patch.object(step_code, "run_step_cli", side_effect=fake_run), \
                    contextlib.chdir(project):
                code = launcher.run_launch(parse_args([]), env)
            self.assertEqual(code, 0)
            self.assertEqual(ensure.call_args.kwargs["endpoint_override"], "http://127.0.0.1:19001/v1")
            document = json.loads((root / "home" / "step-code" / "step-router.config.json").read_text(encoding="utf-8"))
            self.assertEqual(
                document["providers"]["step-router-local"]["baseUrl"], "http://127.0.0.1:19001/v1",
            )

    def test_cli_process_failure_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            project.mkdir()
            env = self._env(root)
            with patch.object(step_code, "ROOT", root / "repo"), \
                    patch.object(step_code, "find_step_cli", return_value="/fake/step.exe"), \
                    patch.object(service, "ensure_service", return_value=service.ServiceEndpoint("http://127.0.0.1:8899/v1", None)), \
                    patch.object(step_code, "run_step_cli", side_effect=step_code.CliLaunchError("cannot exec")), \
                    contextlib.chdir(project), \
                    contextlib.redirect_stderr(_io()) as stderr:
                code = launcher.run_launch(parse_args([]), env)
            self.assertEqual(code, 1)
            self.assertIn("cannot exec", stderr.getvalue())


class SessionBindingAndPreferenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.project = self.root / "project"
        self.project.mkdir()
        self.paths = step_code.product_paths(self.root / "home")
        self.session_dir = step_code.session_dir_for_cwd(self.paths, self.project)
        self.session_dir.mkdir(parents=True)
        self.env = {
            "PATH": os.environ.get("PATH", ""),
            "STEP_ROUTER_HOME": str(self.root / "home"),
            "STEP_PLAN_API_KEY": "sk-synthetic-test-key",
            "STEP5_MODEL_ID": "mock-step-5",
            "STEP37_FLASH_MODEL_ID": "mock-flash",
        }

    def write_session(self, name: str, session_id: str, model: str, mtime: int) -> Path:
        path = self.session_dir / name
        entries = [
            {"type": "session", "id": session_id, "cwd": str(self.project),
             "timestamp": "2026-01-01T00:00:00.000Z"},
            {"type": "model_change", "id": "e1", "parentId": None, "provider": "step-router-local",
             "modelId": model, "timestamp": "2026-01-01T00:00:01.000Z"},
        ]
        path.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n", encoding="utf-8")
        os.utime(path, (mtime, mtime))
        return path

    def append_entries(self, entries: list[dict]) -> None:
        path = self.session_dir / "a.jsonl"
        existing = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        previous = existing[-1].get("id")
        next_id = len(existing) + 1
        with path.open("a", encoding="utf-8") as handle:
            for entry in entries:
                item = dict(entry)
                item.setdefault("id", f"e{next_id}")
                item.setdefault("parentId", previous)
                item.setdefault("timestamp", f"2026-01-01T00:00:{next_id:02d}.000Z")
                previous = item["id"]
                next_id += 1
                handle.write(json.dumps(item) + "\n")

    def launch(self, argv, *, ensure_side_effect=None, cli_side_effect=None):
        captured = {}

        def fake_cli(_cli_path, args, cli_env, cwd):
            captured["args"] = args
            captured["env"] = cli_env
            return cli_side_effect() if cli_side_effect else 0

        ensure_kwargs = {"return_value": service.ServiceEndpoint("http://127.0.0.1:8899/v1", None)}
        if ensure_side_effect is not None:
            ensure_kwargs = {"side_effect": ensure_side_effect}
        with patch.object(step_code, "ROOT", self.root / "repo"), \
                patch.object(step_code, "find_step_cli", return_value="/fake/step.exe"), \
                patch.object(service, "ensure_service", **ensure_kwargs), \
                patch.object(step_code, "run_step_cli", side_effect=fake_cli), \
                contextlib.chdir(self.project):
            code = launcher.run_launch(parse_args(argv), self.env)
        return code, captured

    def test_u01_bare_continue_unknown_model_warns_and_falls_back_to_auto(self):
        self.write_session("a.jsonl", "session-unknown", "some-removed-model", 200)
        self.append_entries([
            {"type": "message", "message": {
                "role": "assistant", "provider": "step-router-local", "model": "some-removed-model",
                "stopReason": "stop", "content": [{"type": "text", "text": "synthetic"}],
            }},
        ])
        with contextlib.redirect_stderr(_io()) as stderr:
            code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertIn("some-removed-model", stderr.getvalue())
        self.assertIn("automatic routing", stderr.getvalue())
        self.assertEqual(
            captured["args"], ["--model", step_code.AUTO_MODEL, "--session", "session-unknown"],
        )
        self.assertNotIn("some-removed-model", captured["args"])
        self.assertIsNone(step_code.load_session_preference(self.paths, self.project, "session-unknown"))
        self.assertIsNone(step_code.load_session_recovery_guard(self.paths, self.project, "session-unknown"))

    def test_u02_session_selector_unknown_model_uses_target_and_auto(self):
        self.write_session("a.jsonl", "session-unknown-abc", "some-removed-model", 100)
        self.append_entries([
            {"type": "message", "message": {
                "role": "assistant", "provider": "step-router-local", "model": "some-removed-model",
                "stopReason": "stop", "content": [{"type": "text", "text": "synthetic"}],
            }},
        ])
        os.utime(self.session_dir / "a.jsonl", (100, 100))
        self.write_session("b.jsonl", "session-newer", step_code.STEP5_MODEL, 200)
        self.assertGreater(
            (self.session_dir / "b.jsonl").stat().st_mtime,
            (self.session_dir / "a.jsonl").stat().st_mtime,
        )
        self.assertEqual(
            step_code.latest_project_session(self.paths, self.project).session_id,
            "session-newer",
        )
        for selector in ("session-unknown-abc", "session-unknown"):
            with self.subTest(selector=selector):
                with contextlib.redirect_stderr(_io()) as stderr:
                    code, captured = self.launch(["--session", selector])
                self.assertEqual(code, 0)
                self.assertIn("some-removed-model", stderr.getvalue())
                self.assertEqual(
                    captured["args"],
                    ["--model", step_code.AUTO_MODEL, "--session", "session-unknown-abc"],
                )

    def test_u03_explicit_model_overrides_unknown_history_and_commits_normally(self):
        self.write_session("a.jsonl", "session-unknown", "some-removed-model", 200)
        self.append_entries([
            {"type": "message", "message": {
                "role": "assistant", "provider": "step-router-local", "model": "some-removed-model",
                "stopReason": "stop", "content": [{"type": "text", "text": "synthetic"}],
            }},
        ])

        def complete_flash():
            self.append_entries([
                {"type": "message", "message": {
                    "role": "assistant", "provider": "step-router-local", "model": "mock-flash",
                    "stopReason": "stop", "content": [{"type": "text", "text": "synthetic"}],
                }},
            ])
            return 0

        with contextlib.redirect_stderr(_io()) as stderr:
            code, captured = self.launch(["-c", "--model", "flash"], cli_side_effect=complete_flash)
        self.assertEqual(code, 0)
        self.assertEqual(stderr.getvalue(), "")
        self.assertEqual(
            captured["args"], ["--model", step_code.FLASH_MODEL, "--session", "session-unknown"],
        )
        self.assertEqual(
            step_code.load_session_preference(self.paths, self.project, "session-unknown")[0],
            step_code.FLASH_MODEL,
        )
        self.assertIsNone(step_code.load_session_recovery_guard(self.paths, self.project, "session-unknown"))
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.FLASH_MODEL, "--session", "session-unknown"],
        )

    def test_u05_failed_flash_override_preserves_unknown_history_auto_fallback(self):
        self.write_session("a.jsonl", "session-unknown", "some-removed-model", 200)
        self.append_entries([
            {"type": "message", "message": {
                "role": "assistant", "provider": "step-router-local", "model": "some-removed-model",
                "stopReason": "stop", "content": [{"type": "text", "text": "synthetic"}],
            }},
        ])
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.AUTO_MODEL, "--session", "session-unknown"],
        )
        code, _captured = self.launch(["-c", "--model", "flash"], cli_side_effect=lambda: 130)
        self.assertEqual(code, 130)
        self.assertIsNone(step_code.load_session_preference(self.paths, self.project, "session-unknown"))
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.AUTO_MODEL, "--session", "session-unknown"],
        )

    def test_u06_failed_flash_override_with_response_preserves_unknown_history_auto(self):
        self.write_session("a.jsonl", "session-unknown", "some-removed-model", 200)
        self.append_entries([
            {"type": "message", "message": {
                "role": "assistant", "provider": "step-router-local", "model": "some-removed-model",
                "stopReason": "stop", "content": [{"type": "text", "text": "synthetic"}],
            }},
        ])

        def failed_flash():
            self.append_entries([
                {"type": "message", "message": {
                    "role": "assistant", "provider": "step-router-local", "model": "mock-flash",
                    "stopReason": "stop", "content": [{"type": "text", "text": "synthetic"}],
                }},
                {"type": "message", "message": {
                    "role": "assistant", "provider": "step-router-local", "model": "mock-flash",
                    "stopReason": "aborted",
                }},
            ])
            return 130

        code, _captured = self.launch(["-c", "--model", "flash"], cli_side_effect=failed_flash)
        self.assertEqual(code, 130)
        self.assertIsNone(step_code.load_session_preference(self.paths, self.project, "session-unknown"))
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.AUTO_MODEL, "--session", "session-unknown"],
        )

    def test_u07_consecutive_failures_and_launch_error_preserve_unknown_history_auto(self):
        self.write_session("a.jsonl", "session-unknown", "some-removed-model", 200)
        self.append_entries([
            {"type": "message", "message": {
                "role": "assistant", "provider": "step-router-local", "model": "some-removed-model",
                "stopReason": "stop", "content": [{"type": "text", "text": "synthetic"}],
            }},
        ])
        code, _captured = self.launch(["-c", "--model", "flash"], cli_side_effect=lambda: 130)
        self.assertEqual(code, 130)

        def fail_launch():
            raise step_code.CliLaunchError("synthetic launch failure")

        code, _captured = self.launch(["-c", "--model", "step5"], cli_side_effect=fail_launch)
        self.assertEqual(code, 1)
        self.assertIsNone(step_code.load_session_preference(self.paths, self.project, "session-unknown"))
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.AUTO_MODEL, "--session", "session-unknown"],
        )

    def test_u08_successful_flash_after_failure_commits_and_clears_unknown_history_guard(self):
        self.write_session("a.jsonl", "session-unknown", "some-removed-model", 200)
        self.append_entries([
            {"type": "message", "message": {
                "role": "assistant", "provider": "step-router-local", "model": "some-removed-model",
                "stopReason": "stop", "content": [{"type": "text", "text": "synthetic"}],
            }},
        ])
        code, _captured = self.launch(["-c", "--model", "flash"], cli_side_effect=lambda: 130)
        self.assertEqual(code, 130)

        def complete_flash():
            self.append_entries([
                {"type": "message", "message": {
                    "role": "assistant", "provider": "step-router-local", "model": "mock-flash",
                    "stopReason": "stop", "content": [{"type": "text", "text": "synthetic"}],
                }},
            ])
            return 0

        code, _captured = self.launch(["-c", "--model", "flash"], cli_side_effect=complete_flash)
        self.assertEqual(code, 0)
        self.assertEqual(
            step_code.load_session_preference(self.paths, self.project, "session-unknown")[0],
            step_code.FLASH_MODEL,
        )
        self.assertIsNone(step_code.load_session_recovery_guard(self.paths, self.project, "session-unknown"))
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.FLASH_MODEL, "--session", "session-unknown"],
        )

    def test_u09_unknown_fallback_scope_and_no_history_compatibility(self):
        self.write_session("a.jsonl", "session-unknown", "some-removed-model", 200)
        self.append_entries([
            {"type": "message", "message": {
                "role": "assistant", "provider": "step-router-local", "model": "some-removed-model",
                "stopReason": "stop", "content": [{"type": "text", "text": "synthetic"}],
            }},
        ])
        code, _captured = self.launch(["-c", "--model", "flash"], cli_side_effect=lambda: 130)
        self.assertEqual(code, 130)
        other_project = self.root / "other-project"
        other_project.mkdir()
        other_dir = step_code.session_dir_for_cwd(self.paths, other_project)
        other_dir.mkdir(parents=True)
        (other_dir / "a.jsonl").write_text(
            json.dumps({"type": "session", "id": "session-unknown", "cwd": str(other_project),
                        "timestamp": "2026-01-01T00:00:00.000Z"}) + "\n"
            + json.dumps({"type": "model_change", "id": "e1", "parentId": None,
                          "provider": "step-router-local", "modelId": step_code.STEP5_MODEL,
                          "timestamp": "2026-01-01T00:00:01.000Z"}) + "\n",
            encoding="utf-8",
        )
        self.assertEqual(
            step_code.resolve_restore_model(self.paths, other_project, router_env=self.env).model,
            step_code.STEP5_MODEL,
        )
        (self.session_dir / "a.jsonl").unlink()
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(captured["args"], ["--continue"])

    def test_u04_known_models_and_no_history_keep_existing_behavior(self):
        for model in (step_code.STEP5_MODEL, step_code.FLASH_MODEL, step_code.AUTO_MODEL):
            with self.subTest(model=model):
                self.write_session("a.jsonl", "session-known", model, 200)
                code, captured = self.launch(["-c"])
                self.assertEqual(code, 0)
                self.assertEqual(
                    captured["args"], ["--model", model, "--session", "session-known"],
                )
        (self.session_dir / "a.jsonl").unlink()
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(captured["args"], ["--continue"])
        code, captured = self.launch(["-r"])
        self.assertEqual(code, 0)
        self.assertEqual(captured["args"], ["--resume"])

    def test_continue_binds_selected_session_even_when_other_session_becomes_newer(self):
        selected = self.write_session("a.jsonl", "session-a", step_code.STEP5_MODEL, 200)
        self.write_session("b.jsonl", "session-b", step_code.FLASH_MODEL, 100)

        def update_other(*_args, **_kwargs):
            os.utime(self.session_dir / "b.jsonl", (300, 300))
            return service.ServiceEndpoint("http://127.0.0.1:8899/v1", None)

        code, captured = self.launch(["-c"], ensure_side_effect=update_other)
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.STEP5_MODEL, "--session", "session-a"],
        )
        self.assertTrue(selected.exists())

    def test_selected_session_disappearing_does_not_fall_back_to_another(self):
        selected = self.write_session("a.jsonl", "session-a", step_code.STEP5_MODEL, 200)
        self.write_session("b.jsonl", "session-b", step_code.FLASH_MODEL, 100)

        def remove_selected(*_args, **_kwargs):
            selected.unlink()
            return service.ServiceEndpoint("http://127.0.0.1:8899/v1", None)

        code, captured = self.launch(["-c"], ensure_side_effect=remove_selected)
        self.assertNotEqual(code, 0)
        self.assertEqual(captured, {})

    def test_continue_without_existing_session_keeps_native_continue_behavior(self):
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(captured["args"], ["--continue"])

    def test_nonzero_cli_exit_never_overwrites_explicit_preference(self):
        self.write_session("a.jsonl", "session-a", step_code.AUTO_MODEL, 200)
        step_code.record_session_preference(
            self.paths, self.project, "session-a", step_code.STEP5_MODEL, recorded_at=1_800_000_000_000,
        )
        for exit_code in (1, 130):
            with self.subTest(exit_code=exit_code):
                def append_success():
                    self.append_entries([
                        {"type": "message", "message": {
                            "role": "assistant", "provider": "step-router-local", "model": "mock-flash",
                            "stopReason": "stop", "content": [{"type": "text", "text": "synthetic"}],
                        }},
                    ])
                    return exit_code

                code, _captured = self.launch(["-c", "--model", "flash"], cli_side_effect=append_success)
                self.assertEqual(code, exit_code)
                preference = step_code.load_session_preference(self.paths, self.project, "session-a")
                self.assertEqual(preference[0], step_code.STEP5_MODEL)
                code, captured = self.launch(["-c"])
                self.assertEqual(code, 0)
                self.assertEqual(
                    captured["args"], ["--model", step_code.STEP5_MODEL, "--session", "session-a"],
                )

    def test_successful_tool_loop_override_is_restored_by_bare_continue(self):
        self.write_session("a.jsonl", "session-a", step_code.AUTO_MODEL, 200)

        def append_tool_loop():
            with (self.session_dir / "a.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "type": "message", "message": {"role": "assistant", "model": "mock-flash",
                                                   "stopReason": "toolUse"},
                }) + "\n")
                handle.write(json.dumps({
                    "type": "message", "message": {"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": "call_1"},
                    ]},
                }) + "\n")
                handle.write(json.dumps({
                    "type": "message", "message": {"role": "assistant", "model": "mock-flash",
                                                   "stopReason": "stop"},
                }) + "\n")
            return 0

        code, _captured = self.launch(["-c", "--model", "flash"], cli_side_effect=append_tool_loop)
        self.assertEqual(code, 0)
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(captured["args"], ["--model", step_code.FLASH_MODEL, "--session", "session-a"])

    def append_native_tool_loop(self, model: str) -> int:
        self.append_entries([
            {"type": "message", "message": {"role": "user", "content": "read note.txt"}},
            {"type": "message", "message": {
                "role": "assistant", "provider": "step-router-local", "model": model, "stopReason": "toolUse",
                "content": [{"type": "toolCall", "id": "call_1", "name": "read",
                             "arguments": {"path": "note.txt"}}],
            }},
            {"type": "message", "message": {
                "role": "toolResult", "toolCallId": "call_1", "toolName": "read",
                "content": [{"type": "text", "text": "synthetic note"}], "isError": False,
            }},
            {"type": "message", "message": {
                "role": "assistant", "provider": "step-router-local", "model": model, "stopReason": "stop",
                "content": [{"type": "text", "text": "done"}],
            }},
        ])
        return 0

    def write_historical_override(self, base: str, first: str, override: str) -> None:
        self.write_session("a.jsonl", "session-a", base, 200)
        self.append_entries([
            {"type": "message", "message": {
                "role": "assistant", "provider": "step-router-local", "model": first,
                "stopReason": "stop", "content": [{"type": "text", "text": "synthetic first"}],
            }},
            {"type": "message", "message": {
                "role": "assistant", "provider": "step-router-local", "model": override,
                "stopReason": "stop", "content": [{"type": "text", "text": "synthetic override"}],
            }},
        ])

    def test_native_tool_loop_auto_to_flash_is_restored_by_bare_continue(self):
        self.write_session("a.jsonl", "session-a", step_code.AUTO_MODEL, 200)
        code, _captured = self.launch(
            ["-c", "--model", "flash"], cli_side_effect=lambda: self.append_native_tool_loop("mock-flash"),
        )
        self.assertEqual(code, 0)
        preference = step_code.load_session_preference(self.paths, self.project, "session-a")
        self.assertEqual(preference[0], step_code.FLASH_MODEL)
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(captured["args"], ["--model", step_code.FLASH_MODEL, "--session", "session-a"])

    def test_native_tool_loop_fixed_step5_to_auto_is_restored_by_bare_continue(self):
        self.write_session("a.jsonl", "session-a", step_code.STEP5_MODEL, 200)
        code, _captured = self.launch(
            ["-c", "--model", "auto"], cli_side_effect=lambda: self.append_native_tool_loop("mock-step-5"),
        )
        self.assertEqual(code, 0)
        preference = step_code.load_session_preference(self.paths, self.project, "session-a")
        self.assertEqual(preference[0], step_code.AUTO_MODEL)
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(captured["args"], ["--model", step_code.AUTO_MODEL, "--session", "session-a"])

    def test_r04_complete_native_tool_loop_with_nonzero_exit_does_not_pin_flash(self):
        self.write_session("a.jsonl", "session-a", step_code.STEP5_MODEL, 200)

        def interrupted_flash():
            self.append_native_tool_loop("mock-flash")
            return 130

        code, _captured = self.launch(["-c", "--model", "flash"], cli_side_effect=interrupted_flash)
        self.assertEqual(code, 130)
        self.assertIsNone(step_code.load_session_preference(self.paths, self.project, "session-a"))
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.STEP5_MODEL, "--session", "session-a"],
        )

    def test_interactive_model_change_is_not_overridden_by_stale_launch_model(self):
        self.write_session("a.jsonl", "session-a", step_code.AUTO_MODEL, 200)

        def change_model_interactively():
            with (self.session_dir / "a.jsonl").open("a", encoding="utf-8") as handle:
                entries = [
                    {"type": "model_change", "id": "e2", "parentId": "e1", "provider": "step-router-local",
                     "modelId": step_code.FLASH_MODEL, "timestamp": "2027-01-01T00:00:00.000Z"},
                    {"type": "message", "id": "e3", "parentId": "e2",
                     "message": {"role": "assistant", "model": "mock-flash", "stopReason": "stop"}},
                ]
                for entry in entries:
                    handle.write(json.dumps(entry) + "\n")
            return 0

        code, _captured = self.launch(["-c", "--model", "step5"], cli_side_effect=change_model_interactively)
        self.assertEqual(code, 0)
        self.assertIsNone(step_code.load_session_preference(self.paths, self.project, "session-a"))
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(captured["args"], ["--model", step_code.FLASH_MODEL, "--session", "session-a"])

    def test_failed_override_does_not_change_next_restore_model(self):
        cases = (
            (step_code.STEP5_MODEL, "flash", "mock-flash", step_code.STEP5_MODEL),
            (step_code.FLASH_MODEL, "step5", "mock-step-5", step_code.FLASH_MODEL),
            (step_code.AUTO_MODEL, "flash", "mock-flash", step_code.AUTO_MODEL),
        )
        for index, (base, override, failed_model, expected) in enumerate(cases):
            with self.subTest(base=base, override=override):
                session_id = f"session-{index}"
                self.write_session("a.jsonl", session_id, base, 200)

                def fail_request(model=failed_model):
                    with (self.session_dir / "a.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps({
                            "type": "message", "id": "e2", "parentId": "e1",
                            "message": {"role": "assistant", "model": model,
                                        "stopReason": "error", "errorMessage": "boom"},
                        }) + "\n")
                    return 1

                code, _captured = self.launch(["-c", "--model", override], cli_side_effect=fail_request)
                self.assertEqual(code, 1)
                code, captured = self.launch(["-c"])
                self.assertEqual(code, 0)
                self.assertEqual(captured["args"], ["--model", expected, "--session", session_id])

    def test_r01_failed_auto_override_does_not_pin_successful_flash_response(self):
        self.write_session("a.jsonl", "session-a", step_code.STEP5_MODEL, 200)
        self.append_entries([
            {"type": "message", "message": {
                "role": "assistant", "provider": "step-router-local", "model": "mock-step-5",
                "stopReason": "stop", "content": [{"type": "text", "text": "initial success"}],
            }},
        ])
        self.assertIsNone(step_code.load_session_preference(self.paths, self.project, "session-a"))

        def interrupted_auto():
            self.append_entries([
                {"type": "message", "message": {"role": "user", "content": "translate hello"}},
                {"type": "message", "message": {
                    "role": "assistant", "provider": "step-router-local", "model": "mock-flash",
                    "stopReason": "stop", "content": [{"type": "text", "text": "synthetic translation"}],
                }},
                {"type": "message", "message": {"role": "user", "content": "continue"}},
                {"type": "message", "message": {
                    "role": "assistant", "provider": "step-router-local", "model": "mock-flash",
                    "stopReason": "aborted",
                }},
            ])
            return 130

        code, _captured = self.launch(["-c", "--model", "auto"], cli_side_effect=interrupted_auto)
        self.assertEqual(code, 130)
        self.assertIsNone(step_code.load_session_preference(self.paths, self.project, "session-a"))
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.STEP5_MODEL, "--session", "session-a"],
        )

    def test_r02_failed_auto_override_does_not_pin_successful_step5_response(self):
        self.write_session("a.jsonl", "session-a", step_code.FLASH_MODEL, 200)

        def failed_auto():
            self.append_entries([
                {"type": "message", "message": {
                    "role": "assistant", "provider": "step-router-local", "model": "mock-step-5",
                    "stopReason": "stop", "content": [{"type": "text", "text": "synthetic"}],
                }},
                {"type": "message", "message": {"role": "user", "content": "continue"}},
                {"type": "message", "message": {
                    "role": "assistant", "provider": "step-router-local", "model": "mock-step-5",
                    "stopReason": "error", "errorMessage": "boom",
                }},
            ])
            return 1

        code, _captured = self.launch(["-c", "--model", "auto"], cli_side_effect=failed_auto)
        self.assertEqual(code, 1)
        self.assertIsNone(step_code.load_session_preference(self.paths, self.project, "session-a"))
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.FLASH_MODEL, "--session", "session-a"],
        )

    def test_r03_incomplete_auto_override_does_not_pin_flash_even_with_zero_exit(self):
        for suffix in ("open-turn", "truncated"):
            with self.subTest(suffix=suffix):
                self.write_session("a.jsonl", "session-a", step_code.STEP5_MODEL, 200)

                def incomplete_auto(suffix=suffix):
                    self.append_entries([
                        {"type": "message", "message": {
                            "role": "assistant", "provider": "step-router-local", "model": "mock-flash",
                            "stopReason": "stop", "content": [{"type": "text", "text": "synthetic"}],
                        }},
                        {"type": "message", "message": {"role": "user", "content": "unfinished"}},
                    ])
                    if suffix == "truncated":
                        with (self.session_dir / "a.jsonl").open("a", encoding="utf-8") as handle:
                            handle.write('{"type":"message","message":')
                    return 0

                code, _captured = self.launch(["-c", "--model", "auto"], cli_side_effect=incomplete_auto)
                self.assertEqual(code, 0)
                self.assertIsNone(step_code.load_session_preference(self.paths, self.project, "session-a"))
                code, captured = self.launch(["-c"])
                self.assertEqual(code, 0)
                self.assertEqual(
                    captured["args"], ["--model", step_code.STEP5_MODEL, "--session", "session-a"],
                )

    def test_r09_new_interactive_model_change_supersedes_failed_launch_guard(self):
        self.write_session("a.jsonl", "session-a", step_code.STEP5_MODEL, 200)

        def failed_auto():
            self.append_entries([
                {"type": "message", "message": {
                    "role": "assistant", "provider": "step-router-local", "model": "mock-flash",
                    "stopReason": "stop", "content": [{"type": "text", "text": "synthetic"}],
                }},
                {"type": "message", "message": {
                    "role": "assistant", "provider": "step-router-local", "model": "mock-flash",
                    "stopReason": "aborted",
                }},
            ])
            return 130

        code, _captured = self.launch(["-c", "--model", "auto"], cli_side_effect=failed_auto)
        self.assertEqual(code, 130)

        def interactive_change():
            self.append_entries([
                {"type": "model_change", "provider": "step-router-local", "modelId": step_code.FLASH_MODEL},
                {"type": "message", "message": {
                    "role": "assistant", "provider": "step-router-local", "model": "mock-flash",
                    "stopReason": "stop", "content": [{"type": "text", "text": "synthetic"}],
                }},
            ])
            return 130

        code, _captured = self.launch(["-c"], cli_side_effect=interactive_change)
        self.assertEqual(code, 130)
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.FLASH_MODEL, "--session", "session-a"],
        )

    def test_r11_mismatched_tool_result_does_not_commit_or_pin_override(self):
        self.write_session("a.jsonl", "session-a", step_code.STEP5_MODEL, 200)

        def mismatched_tool_result():
            self.append_entries([
                {"type": "message", "message": {"role": "user", "content": "read note.txt"}},
                {"type": "message", "message": {
                    "role": "assistant", "provider": "step-router-local", "model": "mock-flash",
                    "stopReason": "toolUse", "content": [
                        {"type": "toolCall", "id": "call_1", "name": "read", "arguments": {"path": "note.txt"}},
                    ],
                }},
                {"type": "message", "message": {
                    "role": "toolResult", "toolCallId": "call_other", "toolName": "read",
                    "content": [{"type": "text", "text": "synthetic note"}], "isError": False,
                }},
                {"type": "message", "message": {
                    "role": "assistant", "provider": "step-router-local", "model": "mock-flash",
                    "stopReason": "stop", "content": [{"type": "text", "text": "done"}],
                }},
            ])
            return 0

        code, _captured = self.launch(["-c", "--model", "flash"], cli_side_effect=mismatched_tool_result)
        self.assertEqual(code, 0)
        self.assertIsNone(step_code.load_session_preference(self.paths, self.project, "session-a"))
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.STEP5_MODEL, "--session", "session-a"],
        )

    def test_r11_empty_failed_override_keeps_existing_preference(self):
        self.write_session("a.jsonl", "session-a", step_code.AUTO_MODEL, 200)
        step_code.record_session_preference(
            self.paths, self.project, "session-a", step_code.STEP5_MODEL, recorded_at=1_800_000_000_000,
        )
        code, _captured = self.launch(["-c", "--model", "flash"], cli_side_effect=lambda: 130)
        self.assertEqual(code, 130)
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.STEP5_MODEL, "--session", "session-a"],
        )

    def test_recovery_guard_write_failure_prevents_cli_launch(self):
        self.write_session("a.jsonl", "session-a", step_code.STEP5_MODEL, 200)
        with patch.object(step_code, "record_session_recovery_guard", side_effect=OSError("synthetic disk error")), \
                contextlib.redirect_stderr(_io()) as stderr:
            code, captured = self.launch(["-c", "--model", "auto"])
        self.assertEqual(code, 1)
        self.assertEqual(captured, {})
        self.assertIn("cannot protect session model recovery", stderr.getvalue())

    def test_r08_historical_explicit_override_without_guard_still_restores_flash(self):
        self.write_session("a.jsonl", "session-a", step_code.STEP5_MODEL, 200)
        self.append_entries([
            {"type": "message", "message": {
                "role": "assistant", "provider": "step-router-local", "model": "mock-step-5",
                "stopReason": "stop", "content": [{"type": "text", "text": "synthetic"}],
            }},
            {"type": "message", "message": {
                "role": "assistant", "provider": "step-router-local", "model": "mock-flash",
                "stopReason": "stop", "content": [{"type": "text", "text": "synthetic"}],
            }},
        ])
        self.assertIsNone(step_code.load_session_preference(self.paths, self.project, "session-a"))
        self.assertIsNone(step_code.load_session_recovery_guard(self.paths, self.project, "session-a"))
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.FLASH_MODEL, "--session", "session-a"],
        )

    def test_g01_failed_auto_preserves_historical_flash_restore_choice(self):
        self.write_session("a.jsonl", "session-a", step_code.STEP5_MODEL, 200)
        self.append_entries([
            {"type": "message", "message": {
                "role": "assistant", "provider": "step-router-local", "model": "mock-step-5",
                "stopReason": "stop", "content": [{"type": "text", "text": "synthetic step5"}],
            }},
            {"type": "message", "message": {
                "role": "assistant", "provider": "step-router-local", "model": "mock-flash",
                "stopReason": "stop", "content": [{"type": "text", "text": "synthetic flash"}],
            }},
        ])
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.FLASH_MODEL, "--session", "session-a"],
        )
        code, _captured = self.launch(["-c", "--model", "auto"], cli_side_effect=lambda: 130)
        self.assertEqual(code, 130)
        self.assertIsNone(step_code.load_session_preference(self.paths, self.project, "session-a"))
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.FLASH_MODEL, "--session", "session-a"],
        )

    def test_g02_failed_auto_preserves_historical_step5_restore_choice(self):
        self.write_historical_override(step_code.FLASH_MODEL, "mock-flash", "mock-step-5")
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.STEP5_MODEL, "--session", "session-a"],
        )
        code, _captured = self.launch(["-c", "--model", "auto"], cli_side_effect=lambda: 1)
        self.assertEqual(code, 1)
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.STEP5_MODEL, "--session", "session-a"],
        )

    def test_g03_failed_auto_with_new_step5_response_preserves_historical_flash(self):
        self.write_historical_override(step_code.STEP5_MODEL, "mock-step-5", "mock-flash")

        def failed_auto():
            self.append_entries([
                {"type": "message", "message": {
                    "role": "assistant", "provider": "step-router-local", "model": "mock-step-5",
                    "stopReason": "stop", "content": [{"type": "text", "text": "synthetic"}],
                }},
                {"type": "message", "message": {
                    "role": "assistant", "provider": "step-router-local", "model": "mock-step-5",
                    "stopReason": "aborted",
                }},
            ])
            return 130

        code, _captured = self.launch(["-c", "--model", "auto"], cli_side_effect=failed_auto)
        self.assertEqual(code, 130)
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.FLASH_MODEL, "--session", "session-a"],
        )

    def test_g04_failed_step5_tool_loop_preserves_historical_flash(self):
        self.write_historical_override(step_code.STEP5_MODEL, "mock-step-5", "mock-flash")

        def failed_step5():
            self.append_native_tool_loop("mock-step-5")
            return 130

        code, _captured = self.launch(["-c", "--model", "step5"], cli_side_effect=failed_step5)
        self.assertEqual(code, 130)
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.FLASH_MODEL, "--session", "session-a"],
        )

    def test_g05_incomplete_auto_preserves_historical_flash(self):
        for suffix in ("open-turn", "truncated"):
            with self.subTest(suffix=suffix):
                self.write_historical_override(step_code.STEP5_MODEL, "mock-step-5", "mock-flash")

                def incomplete_auto(suffix=suffix):
                    self.append_entries([
                        {"type": "message", "message": {
                            "role": "assistant", "provider": "step-router-local", "model": "mock-step-5",
                            "stopReason": "stop", "content": [{"type": "text", "text": "synthetic"}],
                        }},
                        {"type": "message", "message": {"role": "user", "content": "unfinished"}},
                    ])
                    if suffix == "truncated":
                        with (self.session_dir / "a.jsonl").open("a", encoding="utf-8") as handle:
                            handle.write('{"type":"message","message":')
                    return 0

                code, _captured = self.launch(["-c", "--model", "auto"], cli_side_effect=incomplete_auto)
                self.assertEqual(code, 0)
                code, captured = self.launch(["-c"])
                self.assertEqual(code, 0)
                self.assertEqual(
                    captured["args"], ["--model", step_code.FLASH_MODEL, "--session", "session-a"],
                )

    def test_g06_cli_launch_error_preserves_historical_flash(self):
        self.write_historical_override(step_code.STEP5_MODEL, "mock-step-5", "mock-flash")

        def fail_launch():
            raise step_code.CliLaunchError("synthetic launch failure")

        code, _captured = self.launch(["-c", "--model", "auto"], cli_side_effect=fail_launch)
        self.assertEqual(code, 1)
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.FLASH_MODEL, "--session", "session-a"],
        )

    def test_g07_consecutive_failures_preserve_original_historical_flash(self):
        self.write_historical_override(step_code.STEP5_MODEL, "mock-step-5", "mock-flash")
        code, _captured = self.launch(["-c", "--model", "auto"], cli_side_effect=lambda: 130)
        self.assertEqual(code, 130)
        code, _captured = self.launch(["-c", "--model", "step5"], cli_side_effect=lambda: 1)
        self.assertEqual(code, 1)
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.FLASH_MODEL, "--session", "session-a"],
        )

    def test_g08_successful_auto_after_failure_commits_auto_and_clears_guard(self):
        self.write_session("a.jsonl", "session-a", step_code.STEP5_MODEL, 200)
        code, _captured = self.launch(["-c", "--model", "auto"], cli_side_effect=lambda: 130)
        self.assertEqual(code, 130)
        code, _captured = self.launch(
            ["-c", "--model", "auto"],
            cli_side_effect=lambda: self.append_native_tool_loop("mock-flash"),
        )
        self.assertEqual(code, 0)
        self.assertEqual(
            step_code.load_session_preference(self.paths, self.project, "session-a")[0],
            step_code.AUTO_MODEL,
        )
        self.assertIsNone(step_code.load_session_recovery_guard(self.paths, self.project, "session-a"))
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.AUTO_MODEL, "--session", "session-a"],
        )

    def test_g09_new_model_change_after_failure_supersedes_historical_guard(self):
        self.write_historical_override(step_code.STEP5_MODEL, "mock-step-5", "mock-flash")
        code, _captured = self.launch(["-c", "--model", "auto"], cli_side_effect=lambda: 130)
        self.assertEqual(code, 130)

        def interactive_change():
            self.append_entries([
                {"type": "model_change", "provider": "step-router-local", "modelId": step_code.STEP5_MODEL},
                {"type": "message", "message": {
                    "role": "assistant", "provider": "step-router-local", "model": "mock-step-5",
                    "stopReason": "stop", "content": [{"type": "text", "text": "synthetic"}],
                }},
            ])
            return 130

        code, _captured = self.launch(["-c"], cli_side_effect=interactive_change)
        self.assertEqual(code, 130)
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.STEP5_MODEL, "--session", "session-a"],
        )

    def test_r10_other_sessions_projects_and_abandoned_branch_do_not_change_target(self):
        target = self.session_dir / "a.jsonl"
        entries = [
            {"type": "session", "id": "session-a", "cwd": str(self.project),
             "timestamp": "2026-01-01T00:00:00.000Z"},
            {"type": "model_change", "id": "e1", "parentId": None, "provider": "step-router-local",
             "modelId": step_code.STEP5_MODEL, "timestamp": "2026-01-01T00:00:01.000Z"},
            {"type": "message", "id": "e2", "parentId": "e1", "timestamp": "2026-01-01T00:00:02.000Z",
             "message": {"role": "assistant", "provider": "step-router-local", "model": "mock-step-5",
                         "stopReason": "stop"}},
            {"type": "message", "id": "e3", "parentId": "e1", "timestamp": "2026-01-01T00:00:03.000Z",
             "message": {"role": "assistant", "provider": "step-router-local", "model": "mock-flash",
                         "stopReason": "stop"}},
            {"type": "model_change", "id": "e4", "parentId": "e2", "provider": "step-router-local",
             "modelId": step_code.STEP5_MODEL, "timestamp": "2026-01-01T00:00:04.000Z"},
        ]
        target.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n", encoding="utf-8")
        os.utime(target, (200, 200))
        self.write_session("b.jsonl", "session-b", step_code.FLASH_MODEL, 100)
        step_code.record_session_recovery_guard(
            self.paths, self.project, "session-a", model_change_id="e4",
            previous_resolved_model=step_code.STEP5_MODEL, requested_model=step_code.AUTO_MODEL,
            recorded_at=1_800_000_000_000,
        )
        other_project = self.root / "other-project"
        other_project.mkdir()
        other_dir = step_code.session_dir_for_cwd(self.paths, other_project)
        other_dir.mkdir(parents=True)
        (other_dir / "a.jsonl").write_text(
            json.dumps({"type": "session", "id": "session-a", "cwd": str(other_project),
                        "timestamp": "2026-01-01T00:00:00.000Z"}) + "\n"
            + json.dumps({"type": "model_change", "id": "e1", "parentId": None,
                          "provider": "step-router-local", "modelId": step_code.FLASH_MODEL,
                          "timestamp": "2026-01-01T00:00:01.000Z"}) + "\n",
            encoding="utf-8",
        )
        code, captured = self.launch(["-c"])
        self.assertEqual(code, 0)
        self.assertEqual(
            captured["args"], ["--model", step_code.STEP5_MODEL, "--session", "session-a"],
        )
        self.assertEqual(
            step_code.resolve_restore_model(self.paths, other_project, router_env=self.env).model,
            step_code.FLASH_MODEL,
        )


class WrapperScriptTests(unittest.TestCase):
    def test_wrapper_runs_from_any_directory_and_ignores_local_shadow(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "项目 with space"
            shadow = project / "step_router"
            shadow.mkdir(parents=True)
            marker = project / "shadowed.txt"
            (shadow / "__init__.py").write_text(
                f"from pathlib import Path\nPath({str(marker)!r}).write_text('shadowed')\n",
                encoding="utf-8",
            )
            env = {key: value for key, value in os.environ.items() if not key.startswith(("STEP_", "STEPCODE_"))}
            env["PYTHONPATH"] = str(project)
            result = subprocess.run(
                [sys.executable, str(REPO / "scripts" / "sr.py"), "--help"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                cwd=str(project), env=env,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Step Router launcher (sr)", result.stdout)
            self.assertFalse(marker.exists())

    def test_windows_wrappers_and_installer_are_explicit_and_safe(self):
        cmd = (REPO / "scripts" / "sr.cmd").read_text(encoding="utf-8")
        ps1 = (REPO / "scripts" / "sr.ps1").read_text(encoding="utf-8")
        installer = (REPO / "scripts" / "install_sr.ps1").read_text(encoding="utf-8")
        self.assertIn("sr.py", cmd)
        self.assertIn("sr.py", ps1)
        self.assertIn("STEP_ROUTER_PYTHON", cmd)
        self.assertIn("STEP_ROUTER_PYTHON", ps1)
        self.assertIn("-Uninstall", installer)
        self.assertIn("Get-Command sr", installer)
        lowered = installer.lower()
        for forbidden in ("setx", "setenvironmentvariable", "profile.ps1", "currentuser" + "environment"):
            self.assertNotIn(forbidden, lowered)
        self.assertNotIn("setx", (REPO / "scripts" / "init_sr_credentials.ps1").read_text(encoding="utf-8").lower())


def _io():
    import io

    return io.StringIO()


if __name__ == "__main__":
    unittest.main()
