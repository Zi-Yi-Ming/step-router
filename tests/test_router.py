from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from step_router.router import build_docker_command, cleanup_owned_container, render_config, start_router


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
        inspect = subprocess.CompletedProcess([], 0, stdout="other-run\n", stderr="")
        with patch("step_router.router._docker", return_value=inspect) as docker:
            cleanup_owned_container("user-container", "step_router.integration", "run-123")
        self.assertEqual(docker.call_count, 1)

    def test_cleanup_removes_owned_container(self):
        results = [
            subprocess.CompletedProcess([], 0, stdout="run-123\n", stderr=""),
            subprocess.CompletedProcess([], 0, stdout="", stderr=""),
            subprocess.CompletedProcess([], 0, stdout="", stderr=""),
        ]
        with patch("step_router.router._docker", side_effect=results) as docker:
            cleanup_owned_container("owned-container", "step_router.integration", "run-123")
        self.assertEqual(docker.call_count, 3)

    def test_cleanup_reports_container_stop_failure(self):
        results = [
            subprocess.CompletedProcess([], 0, stdout="run-123\n"),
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
            with patch("step_router.router.render_config", return_value=rendered) as render, patch(
                "step_router.router._docker",
                side_effect=[subprocess.CompletedProcess([], 1, stdout="", stderr=""), subprocess.CompletedProcess([], 0, stdout="container-id", stderr="")],
            ):
                code = start_router(env, "isolated-container", config_dir=config_dir)
            self.assertEqual(code, 0)
            self.assertEqual(render.call_args.args[1], rendered)
            self.assertFalse((Path("config") / "router.runtime.yaml").exists())

    def test_paid_api_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                render_config(Path("config/router.yaml"), Path(tmp) / "runtime.yaml", {
                    "STEP_PLAN_BASE_URL": "https://api.stepfun.com/v1",
                    "STEP_PLAN_API_KEY": "secret-key",
                })


if __name__ == "__main__":
    unittest.main()
