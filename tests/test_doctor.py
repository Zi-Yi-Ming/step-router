from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from step_router import launcher, router, service, step_code

REQUIRED = set(step_code.REQUIRED_MODELS)
FULL_ID = "a" * 64
IMAGE_ID = "sha256:" + "b" * 64
SECRET = "sk-synthetic-doctor-secret-987654321"


def running_inspection(fingerprint: str) -> dict:
    return {
        "Id": FULL_ID,
        "Image": IMAGE_ID,
        "Name": "/" + service.CONTAINER,
        "Config": {
            "Image": router.IMAGE,
            "Labels": {
                router.OWNER_LABEL: router.OWNER_VALUE,
                service.PURPOSE_LABEL: service.PURPOSE_VALUE,
                service.PROFILE_LABEL: service.PROFILE_VALUE,
                service.CONFIG_LABEL: fingerprint,
            },
        },
        "State": {"Status": "running"},
        "HostConfig": {"PortBindings": {"8899/tcp": [{"HostIp": "127.0.0.1", "HostPort": "8899"}]}},
        "NetworkSettings": {"Ports": {"8899/tcp": [{"HostIp": "127.0.0.1", "HostPort": "8899"}]}},
    }


class DoctorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.product = self.root / "home"
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.paths = step_code.product_paths(self.product)
        self.base_env = {
            "PATH": "",
            "STEP_ROUTER_HOME": str(self.product),
            "STEP_PLAN_API_KEY": SECRET,
        }

    def run_doctor(self, env=None, argv=("doctor",)):
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(step_code, "ROOT", self.repo), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            code = launcher.main(list(argv)) if env is None else None
            if env is not None:
                options = launcher.parse_args(list(argv))
                code = launcher.run_doctor(env, options.json)
        return code, stdout.getvalue(), stderr.getvalue()

    def all_ok_patches(self, *, running=True, models=REQUIRED, key=SECRET):
        fingerprint = service.config_fingerprint({}) if key else service.config_fingerprint({})
        inspection = running_inspection(fingerprint)
        stack = [
            patch.object(step_code, "find_step_cli", return_value="C:/fake/step.exe"),
            patch.object(step_code, "cli_version", return_value="0.1.3"),
            patch.object(service, "docker_server_version", return_value="29.4.3"),
            patch.object(service, "local_image_id", return_value=IMAGE_ID),
            patch.object(service, "inspect_container", return_value=inspection if running else None),
            patch.object(service, "fetch_models", return_value=(True, models) if running else (False, "refused")),
            patch.object(service, "port_available", return_value=True),
        ]
        if key is None:
            env = {k: v for k, v in self.base_env.items() if k != "STEP_PLAN_API_KEY"}
            stack.append(patch.object(launcher, "router_environment", return_value={"STEP_PLAN_API_KEY": ""}))
        else:
            env = self.base_env
        return stack, env

    def test_doctor_reports_ready_when_running_service_is_healthy(self):
        step_code.ensure_config(self.paths, "http://127.0.0.1:8899/v1")
        stack, env = self.all_ok_patches()
        for patcher in stack:
            patcher.start()
            self.addCleanup(patcher.stop)
        code, stdout, stderr = self.run_doctor(env)
        self.assertEqual(code, 0, stdout + stderr)
        for expected in (
            "[OK] Step Code CLI detected",
            "[OK] Isolated configuration available",
            "[OK] Docker daemon available",
            "[OK] Semantic Router v0.5.0 image available",
            "[OK] Step Plan credential configured",
            "[OK] Router container running",
            "[OK] Messages profile active",
            "[OK] Local HTTP endpoint ready",
            "[OK] Required model aliases available",
            "[--] Live Step Plan connectivity not checked",
            "Ready to launch Step Code.",
        ):
            self.assertIn(expected, stdout)
        self.assertNotIn(SECRET, stdout + stderr)

    def test_doctor_matches_launcher_for_no_key_http_mock_container(self):
        step_code.ensure_config(self.paths, "http://127.0.0.1:8899/v1")
        mock_env = {
            "STEP_PLAN_BASE_URL": "http://host.docker.internal:19080/step_plan/v1",
            "STEP_PLAN_PROTOCOL": "http",
            "STEP5_MODEL_ID": "mock-step-5",
            "STEP37_FLASH_MODEL_ID": "mock-flash",
            "STEP_PLAN_API_KEY": "validation-only",
        }
        inspection = running_inspection(service.config_fingerprint(mock_env))
        env = {k: v for k, v in self.base_env.items() if k != "STEP_PLAN_API_KEY"}
        env.update({k: v for k, v in mock_env.items() if k != "STEP_PLAN_API_KEY"})
        env["STEP_ROUTER_DISABLE_ENV_FILES"] = "1"
        stack = [
            patch.object(step_code, "find_step_cli", return_value="C:/fake/step.exe"),
            patch.object(step_code, "cli_version", return_value="0.1.3"),
            patch.object(service, "docker_server_version", return_value="29.4.3"),
            patch.object(service, "local_image_id", return_value=IMAGE_ID),
            patch.object(service, "inspect_container", return_value=inspection),
            patch.object(service, "fetch_models", return_value=(True, REQUIRED)),
            patch.object(service, "port_available", return_value=True),
        ]
        for patcher in stack:
            patcher.start()
            self.addCleanup(patcher.stop)
        code, stdout, stderr = self.run_doctor(env)
        self.assertEqual(code, 0, stdout + stderr)
        self.assertIn("[--] Step Plan credential configured", stdout)
        self.assertIn("[OK] Running configuration matches current settings", stdout)
        self.assertIn("Ready to launch Step Code.", stdout)

    def test_doctor_reports_ready_to_autostart_when_router_is_stopped(self):
        step_code.ensure_config(self.paths, "http://127.0.0.1:8899/v1")
        stack, env = self.all_ok_patches(running=False)
        for patcher in stack:
            patcher.start()
            self.addCleanup(patcher.stop)
        code, stdout, _stderr = self.run_doctor(env)
        self.assertEqual(code, 0, stdout)
        self.assertIn("[--] Router container running", stdout)
        self.assertIn("starts it automatically", stdout)
        self.assertIn("[OK] Local port 8899", stdout)
        self.assertIn("Ready to launch Step Code.", stdout)

    def test_doctor_not_initialized_does_not_create_configuration(self):
        stack, env = self.all_ok_patches(running=False, key=None)
        for patcher in stack:
            patcher.start()
            self.addCleanup(patcher.stop)
        code, stdout, _stderr = self.run_doctor(env)
        self.assertEqual(code, 1)
        self.assertIn("[--] Isolated configuration available", stdout)
        self.assertIn("created automatically on first `sr`", stdout)
        self.assertIn("Step Plan credential configured", stdout)
        self.assertIn("Not ready to launch Step Code", stdout)
        self.assertNotIn("Ready to launch Step Code.", stdout.replace("Not ready to launch Step Code.", ""))
        self.assertFalse(self.product.exists())
        self.assertNotIn(SECRET, stdout)

    def test_doctor_missing_cli_is_blocking(self):
        step_code.ensure_config(self.paths, "http://127.0.0.1:8899/v1")
        stack, env = self.all_ok_patches()
        stack[0] = patch.object(step_code, "find_step_cli", return_value=None)
        for patcher in stack:
            patcher.start()
            self.addCleanup(patcher.stop)
        code, stdout, _stderr = self.run_doctor(env)
        self.assertEqual(code, 1)
        self.assertIn("[FAIL] Step Code CLI detected", stdout)
        self.assertIn("Not ready to launch Step Code", stdout)

    def test_doctor_docker_unavailable_is_reported_without_side_effects(self):
        step_code.ensure_config(self.paths, "http://127.0.0.1:8899/v1")
        stack, env = self.all_ok_patches()
        stack[2] = patch.object(
            service, "docker_server_version", side_effect=service.ServiceError("Docker daemon unavailable", 1),
        )
        for patcher in stack:
            patcher.start()
            self.addCleanup(patcher.stop)
        with patch("step_router.router._docker", side_effect=AssertionError("doctor must not run docker")):
            code, stdout, _stderr = self.run_doctor(env)
        self.assertEqual(code, 1)
        self.assertIn("[FAIL] Docker daemon available", stdout)
        self.assertIn("[--] Semantic Router v0.5.0 image available", stdout)
        self.assertIn("Not ready to launch Step Code", stdout)

    def test_doctor_missing_image_reports_pull_hint(self):
        step_code.ensure_config(self.paths, "http://127.0.0.1:8899/v1")
        stack, env = self.all_ok_patches(running=False)
        stack[3] = patch.object(service, "local_image_id", return_value=None)
        for patcher in stack:
            patcher.start()
            self.addCleanup(patcher.stop)
        code, stdout, _stderr = self.run_doctor(env)
        self.assertEqual(code, 1)
        self.assertIn("[FAIL] Semantic Router v0.5.0 image available", stdout)
        self.assertIn("docker pull", stdout)

    def test_doctor_running_container_without_ready_http_is_not_ready(self):
        step_code.ensure_config(self.paths, "http://127.0.0.1:8899/v1")
        stack, env = self.all_ok_patches()
        stack[5] = patch.object(service, "fetch_models", return_value=(False, "Connection refused"))
        for patcher in stack:
            patcher.start()
            self.addCleanup(patcher.stop)
        code, stdout, _stderr = self.run_doctor(env)
        self.assertEqual(code, 1)
        self.assertIn("[FAIL] Local HTTP endpoint ready", stdout)
        self.assertIn("[--] Required model aliases available", stdout)
        self.assertNotIn("Ready to launch Step Code.", stdout)

    def test_doctor_missing_model_alias_is_reported(self):
        step_code.ensure_config(self.paths, "http://127.0.0.1:8899/v1")
        stack, env = self.all_ok_patches(models={"step-router"})
        for patcher in stack:
            patcher.start()
            self.addCleanup(patcher.stop)
        code, stdout, _stderr = self.run_doctor(env)
        self.assertEqual(code, 1)
        self.assertIn("[FAIL] Required model aliases available", stdout)
        self.assertIn("step-5-explicit", stdout)

    def test_doctor_invalid_configuration_is_reported(self):
        self.paths.step_code_root.mkdir(parents=True)
        self.paths.config_path.write_text("{broken", encoding="utf-8")
        stack, env = self.all_ok_patches()
        for patcher in stack:
            patcher.start()
            self.addCleanup(patcher.stop)
        code, stdout, _stderr = self.run_doctor(env)
        self.assertEqual(code, 1)
        self.assertIn("[FAIL] Isolated configuration available", stdout)
        self.assertIn("Fix the file or delete it", stdout)
        self.assertEqual(self.paths.config_path.read_text(encoding="utf-8"), "{broken")

    def test_doctor_wrong_profile_container_is_rejected(self):
        step_code.ensure_config(self.paths, "http://127.0.0.1:8899/v1")
        inspection = running_inspection(service.config_fingerprint({}))
        inspection["Config"]["Labels"][service.PROFILE_LABEL] = "openai"
        stack, env = self.all_ok_patches()
        stack[4] = patch.object(service, "inspect_container", return_value=inspection)
        for patcher in stack:
            patcher.start()
            self.addCleanup(patcher.stop)
        code, stdout, _stderr = self.run_doctor(env)
        self.assertEqual(code, 1)
        self.assertIn("[FAIL] Router container running", stdout)
        self.assertIn("Messages profile", stdout)

    def test_doctor_reports_stale_configuration_on_running_container(self):
        step_code.ensure_config(self.paths, "http://127.0.0.1:8899/v1")
        inspection = running_inspection("0" * 64)
        stack, env = self.all_ok_patches()
        stack[4] = patch.object(service, "inspect_container", return_value=inspection)
        for patcher in stack:
            patcher.start()
            self.addCleanup(patcher.stop)
        code, stdout, _stderr = self.run_doctor(env)
        self.assertEqual(code, 1)
        self.assertIn("[FAIL] Running configuration matches current settings", stdout)
        self.assertIn("sr stop", stdout)

    def test_doctor_only_reads_state_and_never_creates_or_modifies_files(self):
        step_code.ensure_config(self.paths, "http://127.0.0.1:8899/v1")
        before = {path: path.read_bytes() for path in self.product.rglob("*") if path.is_file()}
        stack, env = self.all_ok_patches(running=False, key=None)
        for patcher in stack:
            patcher.start()
            self.addCleanup(patcher.stop)
        with patch("step_router.router._docker", side_effect=AssertionError("doctor must not run docker")):
            code, stdout, _stderr = self.run_doctor(env)
        after = {path: path.read_bytes() for path in self.product.rglob("*") if path.is_file()}
        self.assertEqual(before, after)
        self.assertEqual(code, 1)
        self.assertIn("Not ready to launch Step Code", stdout)

    def test_doctor_json_output_is_machine_readable(self):
        step_code.ensure_config(self.paths, "http://127.0.0.1:8899/v1")
        stack, env = self.all_ok_patches()
        for patcher in stack:
            patcher.start()
            self.addCleanup(patcher.stop)
        code, stdout, _stderr = self.run_doctor(env, argv=("doctor", "--json"))
        self.assertEqual(code, 0)
        payload = json.loads(stdout)
        self.assertTrue(payload["ready"])
        self.assertEqual(payload["blockers"], [])
        names = [check["name"] for check in payload["checks"]]
        self.assertIn("Step Code CLI detected", names)
        self.assertIn("Live Step Plan connectivity not checked", names)
        for check in payload["checks"]:
            self.assertIn(check["status"], {"ok", "warn", "fail", "missing", "skipped"})

    def test_doctor_uses_custom_endpoint_override_without_docker(self):
        env = {
            "PATH": "",
            "STEP_ROUTER_HOME": str(self.product),
            step_code.ENDPOINT_ENV: "http://127.0.0.1:19001/v1",
        }
        with patch.object(step_code, "ROOT", self.repo), \
                patch.object(step_code, "find_step_cli", return_value="C:/fake/step.exe"), \
                patch.object(step_code, "cli_version", return_value="0.1.3"), \
                patch.object(service, "fetch_models", return_value=(True, REQUIRED)), \
                patch("step_router.router._docker", side_effect=AssertionError("doctor must not run docker")), \
                redirect_stdout(io.StringIO()) as stdout:
            code = launcher.run_doctor(env, False)
        self.assertEqual(code, 0, stdout.getvalue())
        self.assertIn("[--] Docker daemon available - not used with a custom local endpoint", stdout.getvalue())
        self.assertIn("[OK] Local HTTP endpoint ready - http://127.0.0.1:19001/v1", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
