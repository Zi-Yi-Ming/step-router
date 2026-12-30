from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from step_router import router
from step_router.router import (
    build_docker_command,
    cleanup_owned_container,
    render_config,
    start_router,
    validate_rendered_backends,
)


MOCK_BASE_URL = "http://127.0.0.1:18081/step_plan/v1"
OTHER_MOCK_BASE_URL = "http://127.0.0.1:18082/step_plan/v1"
MOCK_ENV = {
    "STEP_PLAN_BASE_URL": MOCK_BASE_URL,
    "STEP_PLAN_PROTOCOL": "http",
    "STEP_PLAN_API_KEY": "validation-only",
    "STEP5_MODEL_ID": "mock-step-5",
    "STEP37_FLASH_MODEL_ID": "mock-flash",
}

FULL_CONTAINER_ID = "a" * 64
IMAGE_ID = "sha256:" + "b" * 64
EXPECTED_OWNER_LABEL = "step_router.owner"
EXPECTED_OWNER_VALUE = "step-router"


def inspection_result(
    *,
    name: str = router.CONTAINER,
    owner_label: str = EXPECTED_OWNER_LABEL,
    owner_value: str | None = EXPECTED_OWNER_VALUE,
    image: str = router.IMAGE,
    state: str = "running",
    container_id: str = FULL_CONTAINER_ID,
) -> subprocess.CompletedProcess:
    labels = {} if owner_value is None else {owner_label: owner_value}
    payload = [{
        "Id": container_id,
        "Image": IMAGE_ID,
        "Name": "/" + name.lstrip("/"),
        "Config": {"Image": image, "Labels": labels},
        "State": {"Status": state},
    }]
    return subprocess.CompletedProcess([], 0, stdout=json.dumps(payload), stderr="")


def failed_inspection(message: str, returncode: int = 1) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], returncode, stdout="", stderr=message)


class RouterTests(unittest.TestCase):
    def test_render_dual_model_config_without_key_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "router.runtime.yaml"
            render_config(Path("config/router.yaml"), output, {"STEP_PLAN_API_KEY": "secret-key"})
            text = output.read_text(encoding="utf-8")
        self.assertIn("https://api.stepfun.com/step_plan/v1", text)
        self.assertIn('provider_model_id: "step-5"', text)
        self.assertIn('provider_model_id: "step-3.7-flash"', text)
        self.assertNotIn("secret-key", text)

    def test_render_validation_failure_does_not_publish_runtime_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            template = Path(tmp) / "router.yaml"
            output = Path(tmp) / "router.runtime.yaml"
            template.write_text(
                Path("config/router.yaml").read_text(encoding="utf-8").replace(
                    'endpoint: "__STEP_PLAN_BASE_URL__"',
                    'endpoint: "https://unexpected.example/v1"',
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "unexpected backend endpoints"):
                render_config(template, output, {"STEP_PLAN_API_KEY": "secret-key"})
            self.assertFalse(output.exists())
            self.assertFalse(output.with_suffix(".yaml.tmp").exists())

    def test_docker_command_injects_key_by_name(self):
        command = build_docker_command(Path("config/router.runtime.yaml"))
        self.assertIn("STEP_PLAN_API_KEY", command)
        self.assertNotIn("secret-key", " ".join(command))
        self.assertIn("/app/config/router.runtime.yaml", command)
        self.assertIn("127.0.0.1:8899:8899", command)

    def test_docker_command_supports_unique_port_and_owner_label(self):
        command = build_docker_command(
            Path("config/router.runtime.yaml"), container_name="step-router-test-123",
            host_port=19099, labels={"step_router.integration": "run-123"},
        )
        self.assertIn("step-router-test-123", command)
        self.assertIn("127.0.0.1:19099:8899", command)
        self.assertIn("step_router.integration=run-123", command)

    def test_cleanup_does_not_touch_container_with_different_owner(self):
        inspect = inspection_result(
            name="user-container",
            owner_label="step_router.integration", owner_value="other-run",
        )
        with patch("step_router.router._docker", return_value=inspect) as docker, redirect_stderr(io.StringIO()):
            cleanup_owned_container("user-container", "step_router.integration", "run-123")
        self.assertEqual(docker.call_count, 1)

    def test_cleanup_legacy_container_prints_migration_hint(self):
        inspect = inspection_result(
            name="owned-container", owner_label="step_router.integration", owner_value=None,
        )
        with patch("step_router.router._docker", return_value=inspect) as docker, redirect_stderr(
            io.StringIO(),
        ) as stderr:
            self.assertFalse(cleanup_owned_container(
                "owned-container", "step_router.integration", "run-123",
            ))
        self.assertEqual(docker.call_count, 1)
        message = stderr.getvalue().lower()
        self.assertIn("manual", message)
        self.assertIn("migrat", message)
        self.assertIn("docker inspect", message)

    def test_cleanup_removes_owned_container(self):
        for label in ("step_router.integration", "step_router.semantic_capture"):
            with self.subTest(label=label):
                results = [
                    inspection_result(name="owned-container", owner_label=label, owner_value="run-123"),
                    subprocess.CompletedProcess([], 0, stdout="", stderr=""),
                    subprocess.CompletedProcess([], 0, stdout="", stderr=""),
                ]
                with patch("step_router.router._docker", side_effect=results) as docker:
                    cleanup_owned_container("owned-container", label, "run-123")
                self.assertEqual(docker.call_count, 3)
                self.assertEqual(docker.call_args_list[1].args[0], ["docker", "stop", FULL_CONTAINER_ID])
                self.assertEqual(docker.call_args_list[2].args[0], ["docker", "rm", FULL_CONTAINER_ID])

    def test_cleanup_reports_container_stop_failure(self):
        results = [
            inspection_result(name="owned-container", owner_label="step_router.integration", owner_value="run-123"),
            subprocess.CompletedProcess([], 1, stdout="", stderr="stop failed"),
        ]
        with patch("step_router.router._docker", side_effect=results) as docker:
            self.assertFalse(cleanup_owned_container("owned-container", "step_router.integration", "run-123"))
        self.assertEqual(docker.call_count, 2)

    def test_start_router_uses_isolated_config_dir(self):
        env = {"STEP_PLAN_API_KEY": "secret-key"}
        with tempfile.TemporaryDirectory() as tmp:
            config_dir = Path(tmp)
            rendered = config_dir / "router.runtime.yaml"
            project_runtime = Path("config/router.runtime.yaml")
            existed = project_runtime.exists()
            original = project_runtime.read_bytes() if existed else None
            with patch("step_router.router.render_config", return_value=rendered) as render, patch(
                "step_router.router._docker",
                side_effect=[
                    failed_inspection("Error: No such object: isolated-container"),
                    subprocess.CompletedProcess([], 0, stdout="container-id", stderr=""),
                ],
            ):
                code = start_router(env, "isolated-container", config_dir=config_dir)
            self.assertEqual(code, 0)
            self.assertEqual(render.call_args.args[1], rendered)
            self.assertEqual(project_runtime.exists(), existed)
            if original is not None:
                self.assertEqual(project_runtime.read_bytes(), original)

    def test_paid_api_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                render_config(Path("config/router.yaml"), Path(tmp) / "runtime.yaml", {
                    "STEP_PLAN_BASE_URL": "https://api.stepfun.com/v1",
                    "STEP_PLAN_API_KEY": "secret-key",
                })


class DockerLifecycleSafetyTests(unittest.TestCase):
    def test_start_and_validate_forward_the_same_profile(self):
        for action in ("start", "validate"):
            for profile in ("openai", "messages"):
                with self.subTest(action=action, profile=profile), patch(
                    "step_router.router.load_project_env", return_value=MOCK_ENV,
                ), patch(
                    "step_router.router.start_router", return_value=0,
                ) as start, patch("step_router.router.validate_config", return_value={"valid": True}) as validate, redirect_stdout(io.StringIO()):
                    self.assertEqual(router.main([action, "--profile", profile]), 0)
                    called = start if action == "start" else validate
                    self.assertEqual(called.call_args.kwargs["profile"], profile)

    def test_invalid_profile_is_rejected_by_argparse(self):
        for action in ("start", "validate"):
            with self.subTest(action=action), redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as raised:
                    router.main([action, "--profile", "invalid"])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("invalid choice", stderr.getvalue())

    def test_cli_start_passes_project_owner_label(self):
        with patch("step_router.router.load_project_env", return_value=MOCK_ENV), patch(
            "step_router.router.start_router", return_value=0,
        ) as start:
            self.assertEqual(router.main(["start"]), 0)
        self.assertEqual(
            start.call_args.kwargs.get("labels"),
            {EXPECTED_OWNER_LABEL: EXPECTED_OWNER_VALUE},
        )

    def test_start_router_preserves_custom_label_without_project_owner(self):
        env = {"STEP_PLAN_API_KEY": "secret-key"}
        with tempfile.TemporaryDirectory() as tmp:
            config_dir = Path(tmp)
            with patch("step_router.router.render_config", return_value=config_dir / "router.runtime.yaml"), patch(
                "step_router.router._docker",
                side_effect=[
                    failed_inspection("Error: No such object: custom-container"),
                    subprocess.CompletedProcess([], 0, stdout="container-id", stderr=""),
                ],
            ) as docker, redirect_stdout(io.StringIO()):
                self.assertEqual(start_router(
                    env,
                    "custom-container",
                    config_dir=config_dir,
                    labels={"step_router.integration": "run-123"},
                ), 0)
        command = docker.call_args_list[1].args[0]
        self.assertIn("step_router.integration=run-123", command)
        self.assertNotIn(f"{EXPECTED_OWNER_LABEL}={EXPECTED_OWNER_VALUE}", command)

    def test_start_router_reports_readiness_not_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_dir = Path(tmp)
            with patch("step_router.router.render_config", return_value=config_dir / "router.runtime.yaml"), patch(
                "step_router.router._docker",
                side_effect=[
                    failed_inspection("Error: No such container: step-router"),
                    subprocess.CompletedProcess([], 0, stdout="container-id", stderr=""),
                ],
            ), redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(start_router(
                    {"STEP_PLAN_API_KEY": "secret-key"}, config_dir=config_dir,
                ), 0)
        self.assertIn("readiness", stdout.getvalue().lower())
        self.assertIn("not checked", stdout.getvalue().lower())

    def test_start_router_only_creates_after_explicit_missing_inspection(self):
        cases = [
            ("Error: No such object: step-router", True, "does not exist"),
            ("Error: No such container: step-router", True, "does not exist"),
            ("Cannot connect to the Docker daemon", False, "daemon"),
            ("permission denied while connecting to Docker", False, "permission"),
            ("unexpected inspect failure", False, "inspect"),
        ]
        for message, should_start, expected_output in cases:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as tmp:
                config_dir = Path(tmp)
                with patch("step_router.router.render_config", return_value=config_dir / "router.runtime.yaml") as render, patch(
                    "step_router.router._docker",
                    side_effect=[
                        failed_inspection(message),
                        subprocess.CompletedProcess([], 0, stdout="container-id", stderr=""),
                    ],
                ) as docker, redirect_stderr(io.StringIO()) as stderr, redirect_stdout(io.StringIO()):
                    code = start_router({"STEP_PLAN_API_KEY": "secret-key"}, config_dir=config_dir)
                self.assertEqual(code, 0 if should_start else 1)
                self.assertEqual(render.call_count, 1 if should_start else 0)
                self.assertEqual(docker.call_count, 2 if should_start else 1)
                if not should_start:
                    self.assertIn(expected_output, stderr.getvalue().lower())

    def test_start_router_does_not_create_when_container_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_dir = Path(tmp)
            with patch("step_router.router.render_config") as render, patch(
                "step_router.router._docker", return_value=inspection_result(),
            ) as docker, redirect_stderr(io.StringIO()) as stderr:
                code = start_router({"STEP_PLAN_API_KEY": "secret-key"}, config_dir=config_dir)
        self.assertEqual(code, 1)
        render.assert_not_called()
        self.assertEqual(docker.call_count, 1)
        self.assertIn("already exists", stderr.getvalue())

    def test_start_router_reports_missing_docker_cli(self):
        with tempfile.TemporaryDirectory() as tmp, patch(
            "step_router.router._docker", side_effect=FileNotFoundError,
        ), redirect_stderr(io.StringIO()) as stderr:
            try:
                code = start_router(
                    {"STEP_PLAN_API_KEY": "secret-key"}, config_dir=Path(tmp),
                )
            except FileNotFoundError:
                self.fail("start_router must report a missing Docker CLI without raising")
        self.assertEqual(code, 1)
        self.assertIn("Docker CLI not found", stderr.getvalue())

    def test_stop_uses_full_container_id_after_validation(self):
        results = [
            inspection_result(),
            subprocess.CompletedProcess([], 0, stdout="", stderr=""),
            subprocess.CompletedProcess([], 0, stdout="", stderr=""),
        ]
        with patch("step_router.router._docker", side_effect=results) as docker, redirect_stdout(io.StringIO()):
            self.assertEqual(router.stop_router(), 0)
        self.assertEqual(docker.call_args_list[0].args[0], ["docker", "inspect", router.CONTAINER])
        self.assertEqual(docker.call_args_list[1].args[0], ["docker", "stop", FULL_CONTAINER_ID])
        self.assertEqual(docker.call_args_list[2].args[0], ["docker", "rm", FULL_CONTAINER_ID])

    def test_stop_rejects_invalid_container_id_without_stopping(self):
        cases = {
            "short": "a" * 63,
            "empty": "",
            "non_hex": "g" * 64,
            "image_digest": IMAGE_ID,
        }
        for case, container_id in cases.items():
            with self.subTest(case=case), patch(
                "step_router.router._docker", return_value=inspection_result(container_id=container_id),
            ) as docker, redirect_stderr(io.StringIO()) as stderr:
                self.assertEqual(router.stop_router(), 1)
            self.assertEqual(docker.call_count, 1)
            self.assertIn("full container id", stderr.getvalue().lower())

    def test_stop_rejects_unsafe_inspection_without_stopping(self):
        cases = [
            (inspection_result(name="other-container"), "name"),
            (inspection_result(owner_value=None), "manual"),
            (inspection_result(owner_value="other-owner"), "owner label"),
            (inspection_result(image="other/image:latest"), "image"),
        ]
        for inspected, expected_output in cases:
            with self.subTest(expected_output=expected_output), patch(
                "step_router.router._docker", return_value=inspected,
            ) as docker, redirect_stderr(io.StringIO()) as stderr:
                self.assertEqual(router.stop_router(), 1)
            self.assertEqual(docker.call_count, 1)
            self.assertEqual(docker.call_args.args[0][:2], ["docker", "inspect"])
            self.assertIn(expected_output, stderr.getvalue().lower())

    def test_stop_explains_legacy_container_migration(self):
        with patch("step_router.router._docker", return_value=inspection_result(owner_value=None)), redirect_stderr(
            io.StringIO(),
        ) as stderr:
            self.assertEqual(router.stop_router(), 1)
        message = stderr.getvalue().lower()
        self.assertIn("manual", message)
        self.assertIn("migrat", message)
        self.assertIn("docker inspect", message)

    def test_stop_classifies_inspect_failures(self):
        cases = [
            (failed_inspection("Error: No such object: step-router"), "does not exist"),
            (failed_inspection("Cannot connect to the Docker daemon at unix:///var/run/docker.sock"), "daemon unavailable"),
            (failed_inspection(
                "failed to connect to the Docker API at npipe:////./pipe/dockerDesktopLinuxEngine; "
                "check if the path is correct and if the daemon is running: "
                "open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified."
            ), "daemon unavailable"),
            (failed_inspection("permission denied while trying to connect to the Docker daemon socket"), "permission denied"),
            (failed_inspection("unexpected inspect failure"), "inspect"),
        ]
        for inspected, expected_output in cases:
            with self.subTest(expected_output=expected_output), patch(
                "step_router.router._docker", return_value=inspected,
            ) as docker, redirect_stderr(io.StringIO()) as stderr:
                self.assertEqual(router.stop_router(), 1)
            self.assertEqual(docker.call_count, 1)
            self.assertIn(expected_output, stderr.getvalue().lower())
            self.assertNotIn("not running", stderr.getvalue().lower())

    def test_stop_reports_missing_docker_cli(self):
        with patch("step_router.router._docker", side_effect=FileNotFoundError), redirect_stderr(
            io.StringIO(),
        ) as stderr:
            try:
                code = router.stop_router()
            except FileNotFoundError:
                self.fail("stop_router must report a missing Docker CLI without raising")
        self.assertEqual(code, 1)
        self.assertIn("Docker CLI not found", stderr.getvalue())

    def test_stop_reports_docker_execution_permission_error(self):
        with patch("step_router.router._docker", side_effect=PermissionError), redirect_stderr(
            io.StringIO(),
        ) as stderr:
            try:
                code = router.stop_router()
            except PermissionError:
                self.fail("stop_router must report a Docker execution permission error without raising")
        self.assertEqual(code, 1)
        self.assertIn("permission denied", stderr.getvalue().lower())

    def test_status_distinguishes_running_and_exited(self):
        for state in ("running", "exited"):
            with self.subTest(state=state), patch(
                "step_router.router._docker", return_value=inspection_result(state=state),
            ), redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(router.status_router(), 0)
            output = stdout.getvalue().lower()
            self.assertIn(state, output)
            if state == "exited":
                self.assertIn("not running", output)

    def test_status_rejects_same_name_container_from_another_owner(self):
        with patch("step_router.router._docker", return_value=inspection_result(owner_value="other-owner")), redirect_stderr(
            io.StringIO(),
        ) as stderr:
            self.assertEqual(router.status_router(), 1)
        self.assertIn("owner label", stderr.getvalue().lower())

    def test_status_does_not_report_every_inspect_failure_as_not_running(self):
        cases = [
            (failed_inspection("Error: No such object: step-router"), "does not exist"),
            (failed_inspection("Cannot connect to the Docker daemon"), "daemon"),
            (failed_inspection("permission denied"), "permission"),
        ]
        for inspected, expected_output in cases:
            with self.subTest(expected_output=expected_output), patch(
                "step_router.router._docker", return_value=inspected,
            ), redirect_stderr(io.StringIO()) as stderr:
                self.assertEqual(router.status_router(), 1)
            self.assertIn(expected_output, stderr.getvalue().lower())

    def test_stop_and_status_do_not_load_project_env_or_resolve_key(self):
        for action in ("stop", "status"):
            with self.subTest(action=action), patch(
                "step_router.router.load_project_env", return_value={},
            ) as load_env, patch("step_router.router.resolve_api_key") as resolve_key, patch(
                "step_router.router._docker", return_value=inspection_result(),
            ), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(router.main([action]), 0)
            load_env.assert_not_called()
            resolve_key.assert_not_called()

    def test_stop_and_status_work_with_broken_env_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text("this is not a valid env line\n", encoding="utf-8")
            for action in ("stop", "status"):
                with self.subTest(action=action), patch.object(router, "ROOT", root), patch(
                    "step_router.router._docker", return_value=inspection_result(),
                ), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    code = None
                    try:
                        code = router.main([action])
                    except ValueError:
                        self.fail(f"{action} must not parse a broken .env file")
                self.assertEqual(code, 0)

    def test_docker_subprocess_uses_process_environment_not_project_env(self):
        project_env = {
            "STEP_PLAN_API_KEY": "secret-key",
            "STEP_PLAN_BASE_URL": MOCK_BASE_URL,
            "DOCKER_HOST": "tcp://project-daemon:2375",
            "DOCKER_CONTEXT": "project-context",
        }
        process_env = {
            "PATH": "process-path",
            "DOCKER_HOST": "unix:///real-docker.sock",
            "DOCKER_CONTEXT": "real-context",
        }
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, process_env, clear=True,
        ), patch("step_router.router.render_config", return_value=Path(tmp) / "router.runtime.yaml"), patch(
            "step_router.router.subprocess.run",
            side_effect=[
                failed_inspection("Error: No such object: step-router"),
                subprocess.CompletedProcess([], 0, stdout="container-id", stderr=""),
            ],
        ) as run, redirect_stdout(io.StringIO()):
            self.assertEqual(start_router(project_env, config_dir=Path(tmp)), 0)
        inspect_env = run.call_args_list[0].kwargs["env"]
        start_env = run.call_args_list[1].kwargs["env"]
        self.assertIsNotNone(inspect_env)
        self.assertEqual(inspect_env["DOCKER_HOST"], process_env["DOCKER_HOST"])
        self.assertEqual(inspect_env["DOCKER_CONTEXT"], process_env["DOCKER_CONTEXT"])
        self.assertNotIn("STEP_PLAN_API_KEY", inspect_env)
        self.assertEqual(start_env["DOCKER_HOST"], process_env["DOCKER_HOST"])
        self.assertEqual(start_env["DOCKER_CONTEXT"], process_env["DOCKER_CONTEXT"])
        self.assertEqual(start_env["STEP_PLAN_API_KEY"], "secret-key")
        self.assertNotIn("STEP_PLAN_BASE_URL", start_env)

    def test_validate_subprocess_only_adds_validation_variables(self):
        project_env = {
            **MOCK_ENV,
            "DOCKER_HOST": "tcp://project-daemon:2375",
            "DOCKER_CONTEXT": "project-context",
        }
        process_env = {
            "PATH": "process-path",
            "DOCKER_HOST": "unix:///real-docker.sock",
            "DOCKER_CONTEXT": "real-context",
        }
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, process_env, clear=True,
        ), patch("step_router.router.find_cli", return_value="vllm-sr"), patch(
            "step_router.router.render_config", return_value=Path(tmp) / "router.runtime.yaml",
        ), patch(
            "step_router.router.subprocess.run",
            return_value=subprocess.CompletedProcess([], 0, stdout="valid", stderr=""),
        ) as run:
            result = router.validate_config(project_env)
        self.assertTrue(result["valid"])
        validation_env = run.call_args.kwargs["env"]
        self.assertEqual(validation_env["DOCKER_HOST"], process_env["DOCKER_HOST"])
        self.assertEqual(validation_env["DOCKER_CONTEXT"], process_env["DOCKER_CONTEXT"])
        self.assertEqual(validation_env["STEP_PLAN_API_KEY"], MOCK_ENV["STEP_PLAN_API_KEY"])
        self.assertEqual(validation_env["STEP_PLAN_BASE_URL"], MOCK_ENV["STEP_PLAN_BASE_URL"])

    def test_cleanup_refuses_unsafe_inspection(self):
        cases = [
            ("name", inspection_result(name="other-container", owner_label="step_router.integration", owner_value="run-123")),
            ("missing_owner", inspection_result(name="owned-container", owner_label="step_router.integration", owner_value=None)),
            ("wrong_owner", inspection_result(name="owned-container", owner_label="step_router.integration", owner_value="other-run")),
            ("wrong_image", inspection_result(name="owned-container", owner_label="step_router.integration", owner_value="run-123", image="other/image")),
            ("invalid_id", inspection_result(name="owned-container", owner_label="step_router.integration", owner_value="run-123", container_id=IMAGE_ID)),
        ]
        for case, inspected in cases:
            with self.subTest(case=case), patch(
                "step_router.router._docker", return_value=inspected,
            ) as docker, redirect_stderr(io.StringIO()):
                self.assertFalse(cleanup_owned_container(
                    "owned-container", "step_router.integration", "run-123",
                ))
            self.assertEqual(docker.call_count, 1)


class BackendYamlValidationTests(unittest.TestCase):
    def assert_invalid(self, text: str, message: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "router.runtime.yaml"
            config.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, message):
                validate_rendered_backends(config, MOCK_BASE_URL)

    def test_accepts_inline_backend_refs_in_every_model(self):
        text = (
            "providers:\n  models:\n"
            f"    - {{name: one, backend_refs: [{{endpoint: '{MOCK_BASE_URL}'}}]}}\n"
            "    - name: two\n      backend_refs:\n"
            f"        - {{name: two, endpoint: '{MOCK_BASE_URL}'}}\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "router.runtime.yaml"
            config.write_text(text, encoding="utf-8")
            validate_rendered_backends(config, MOCK_BASE_URL)

    def test_rejects_missing_endpoint_in_inline_backend_ref(self):
        self.assert_invalid(
            "providers:\n  models:\n"
            f"    - name: visible\n      backend_refs:\n        - endpoint: {MOCK_BASE_URL}\n"
            "    - name: hidden\n      backend_refs: [{name: hidden}]\n",
            "endpoint",
        )

    def test_rejects_invalid_inline_endpoint_values(self):
        for value in ("null", "42", "[]", "{}", "''", "not-a-url", "'http://127.0.0.1:bad/step_plan/v1'"):
            with self.subTest(value=value):
                self.assert_invalid(
                    "providers:\n  models:\n"
                    f"    - name: visible\n      backend_refs:\n        - endpoint: {MOCK_BASE_URL}\n"
                    f"    - name: hidden\n      backend_refs: [{{endpoint: {value}}}]\n",
                    "endpoint",
                )

    def test_rejects_inconsistent_inline_endpoint_in_later_model(self):
        self.assert_invalid(
            "providers:\n  models:\n"
            f"    - name: visible\n      backend_refs:\n        - endpoint: {MOCK_BASE_URL}\n"
            f"    - name: hidden\n      backend_refs: [{{endpoint: '{OTHER_MOCK_BASE_URL}'}}]\n",
            "unexpected backend endpoints",
        )

    def test_rejects_inconsistent_inline_endpoint_in_later_backend_ref(self):
        self.assert_invalid(
            "providers:\n  models:\n    - name: one\n      backend_refs:\n"
            f"        - endpoint: {MOCK_BASE_URL}\n"
            f"        - {{endpoint: '{OTHER_MOCK_BASE_URL}'}}\n",
            "unexpected backend endpoints",
        )

    def test_rejects_abnormal_backend_ref_structures(self):
        for refs in ("{endpoint: %s}" % MOCK_BASE_URL, "[]", "null", "[null]", "[42]"):
            with self.subTest(refs=refs):
                self.assert_invalid(
                    "providers:\n  models:\n"
                    f"    - name: visible\n      backend_refs:\n        - endpoint: {MOCK_BASE_URL}\n"
                    f"    - name: hidden\n      backend_refs: {refs}\n",
                    "backend_refs",
                )

    def test_rejects_abnormal_provider_model_containers(self):
        for providers in ("[]", "{models: {}}", "{models: [null]}"):
            with self.subTest(providers=providers):
                self.assert_invalid(
                    f"providers: {providers}\nmetadata:\n  endpoint: {MOCK_BASE_URL}\n",
                    "providers|models",
                )

    def test_rejects_duplicate_yaml_keys(self):
        self.assert_invalid(
            "providers:\n  models:\n    - name: one\n      backend_refs:\n"
            f"        - endpoint: {OTHER_MOCK_BASE_URL}\n          endpoint: {MOCK_BASE_URL}\n",
            "duplicate",
        )

    def test_inline_validation_failure_preserves_existing_runtime_file(self):
        template_text = Path("config/router.yaml").read_text(encoding="utf-8")
        backend_ref = (
            '        - name: step-plan-step37-flash\n'
            '          provider: __ROUTER_BACKEND_PROVIDER__\n'
            '          endpoint: "__STEP_PLAN_BASE_URL__"\n'
            '          protocol: "__STEP_PLAN_PROTOCOL__"\n'
            '          weight: 100\n'
            '          auth:\n'
            '            __ROUTER_AUTH_EXTRA__\n'
            '            api_key_env: STEP_PLAN_API_KEY\n'
        )
        first, remaining = template_text.split(backend_ref, 1)
        inline_ref = (
            f'        - {{name: step-plan-step37-flash, provider: openai-compatible, '
            f'endpoint: "{OTHER_MOCK_BASE_URL}", protocol: http, weight: 100, '
            'auth: {api_key_env: STEP_PLAN_API_KEY}}\n'
        )
        template_text = first + inline_ref + remaining
        with tempfile.TemporaryDirectory() as tmp:
            template = Path(tmp) / "router.yaml"
            output = Path(tmp) / "router.runtime.yaml"
            template.write_text(template_text, encoding="utf-8")
            output.write_text("existing runtime config\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unexpected backend endpoints"):
                render_config(template, output, MOCK_ENV)
            self.assertEqual(output.read_text(encoding="utf-8"), "existing runtime config\n")
            self.assertFalse(output.with_suffix(".yaml.tmp").exists())


class ModelIdentityYamlValidationTests(unittest.TestCase):
    def assert_invalid(self, providers: str, entrypoints: str, message: str) -> None:
        text = (
            f"{providers}\n{entrypoints}\n"
            f"metadata:\n  endpoint: {MOCK_BASE_URL}\n"
            "auth:\n  api_key_env: STEP_PLAN_API_KEY\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            template = Path(tmp) / "router.yaml"
            output = Path(tmp) / "router.runtime.yaml"
            template.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, message):
                render_config(template, output, MOCK_ENV)
            self.assertFalse(output.exists())

    def test_rejects_duplicate_inline_provider_model_ids(self):
        self.assert_invalid(
            "providers:\n  models:\n"
            '    - {name: one, provider_model_id: "same-model"}\n'
            '    - {name: two, provider_model_id: "same-model"}\n',
            "entrypoints: []\n",
            "distinct provider_model_id",
        )

    def test_rejects_inline_provider_id_matching_flow_entrypoint_names(self):
        self.assert_invalid(
            "providers:\n  models:\n"
            '    - {name: one, provider_model_id: "step-router"}\n',
            "entrypoints: [{model_names: [step-router]}]\n",
            "must not match entrypoint",
        )

    def test_rejects_provider_id_matching_block_entrypoint_names(self):
        self.assert_invalid(
            "providers:\n  models:\n"
            '    - name: one\n      provider_model_id: "step-router"\n',
            "entrypoints:\n  - model_names:\n      - step-router\n",
            "must not match entrypoint",
        )

    def test_rejects_missing_or_non_string_provider_model_ids(self):
        for field in ("", "provider_model_id: null", "provider_model_id: [step-router]"):
            with self.subTest(field=field):
                self.assert_invalid(
                    "providers:\n  models:\n"
                    f"    - name: one\n      {field}\n",
                    "entrypoints: []\n",
                    "provider_model_id",
                )

    def test_rejects_missing_or_non_list_entrypoint_model_names(self):
        for field in ("recipe: default", "model_names: step-router", "model_names: []", "model_names: [step-router, 42]"):
            with self.subTest(field=field):
                self.assert_invalid(
                    "providers:\n  models:\n"
                    '    - name: one\n      provider_model_id: "step-router"\n',
                    f"entrypoints:\n  - {field}\n",
                    "model_names",
                )


if __name__ == "__main__":
    unittest.main()
