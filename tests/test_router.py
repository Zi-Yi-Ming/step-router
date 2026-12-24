from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from step_router.router import build_docker_command, render_config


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

    def test_docker_command_injects_key_by_name(self):
        command = build_docker_command(Path("config/router.runtime.yaml"))
        self.assertIn("STEP_PLAN_API_KEY", command)
        self.assertNotIn("secret-key", " ".join(command))
        self.assertIn("/app/config/router.runtime.yaml", command)
        self.assertIn("127.0.0.1:8899:8899", command)

    def test_paid_api_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                render_config(Path("config/router.yaml"), Path(tmp) / "runtime.yaml", {
                    "STEP_PLAN_BASE_URL": "https://api.stepfun.com/v1",
                    "STEP_PLAN_API_KEY": "secret-key",
                })


if __name__ == "__main__":
    unittest.main()
