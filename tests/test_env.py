from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from step_router.env import load_project_env, parse_env_file


class EnvTests(unittest.TestCase):
    def test_parse_env_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text("# comment\nSTEP_PLAN_API_KEY=file-key\nSTEP5_MODEL_ID=\"step-5\"\n", encoding="utf-8")
            values = parse_env_file(path)
        self.assertEqual(values["STEP_PLAN_API_KEY"], "file-key")
        self.assertEqual(values["STEP5_MODEL_ID"], "step-5")

    def test_process_environment_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text("STEP_PLAN_API_KEY=file-key\n", encoding="utf-8")
            values = load_project_env(root, {"STEP_PLAN_API_KEY": "process-key"})
        self.assertEqual(values["STEP_PLAN_API_KEY"], "process-key")

    def test_missing_file_is_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            values = load_project_env(Path(tmp), {})
        self.assertEqual(values, {})


if __name__ == "__main__":
    unittest.main()
