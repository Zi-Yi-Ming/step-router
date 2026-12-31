"""Verify CLI import boundaries in fresh interpreters with external commands mocked."""

import json
import os
import subprocess
import sys
import tempfile
import unittest


CHILD = r'''
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

argv = json.loads(sys.argv[1])
before = set(sys.modules)
import step_router.__main__ as cli
after_import = set(sys.modules)

def inspection_payload(name):
    return json.dumps([{
        "Id": "a" * 64,
        "Image": "sha256:" + "b" * 64,
        "Name": "/" + name,
        "Config": {
            "Image": "ghcr.io/vllm-project/semantic-router/vllm-sr:v0.5.0",
            "Labels": {
                "step_router.owner": "step-router",
                "step_router.purpose": "step-code",
                "step_router.profile": "messages",
                "step_router.config_sha256": "f" * 64,
            },
        },
        "State": {"Status": "running"},
        "HostConfig": {"PortBindings": {"8899/tcp": [{"HostIp": "127.0.0.1", "HostPort": "8899"}]}},
        "NetworkSettings": {"Ports": {"8899/tcp": [{"HostIp": "127.0.0.1", "HostPort": "8899"}]}},
    }])

def fake_run(args, **kwargs):
    if args[0] == "docker":
        if "inspect" in args:
            if argv[1] in {"stop", "status"}:
                name = args[2] if len(args) > 2 else "step-router-cli-test"
                return subprocess.CompletedProcess(args, 0, inspection_payload(name), "")
            return subprocess.CompletedProcess(args, 1, "", "Error: No such object: step-router-cli-test")
        return subprocess.CompletedProcess(args, 0, "container-id", "")
    if "vllm-sr" in args[0]:
        return subprocess.CompletedProcess(args, 0, "valid", "")
    raise AssertionError(f"unexpected external command: {args[0]}")

real_exists = Path.exists
def no_project_env(path):
    return False if path.name == ".env" else real_exists(path)

with patch("subprocess.run", side_effect=fake_run), \
     patch("shutil.which", return_value="/mock/vllm-sr"), \
     patch.object(Path, "exists", no_project_env):
    try:
        code = int(cli.main(argv) or 0)
    except SystemExit as exc:
        code = int(exc.code or 0)

after_main = set(sys.modules)
def business(modules):
    return {name for name in modules if name == "step_router" or name.startswith("step_router.")}
print("RESULT:" + json.dumps({
    "code": code,
    "loaded_import": sorted(business(after_import - before)),
    "loaded_main": sorted(business(after_main - after_import)),
}))
sys.exit(code)
'''

FORBIDDEN = {
    "step_router.cache", "step_router.client", "step_router.experiment",
    "step_router.importer", "step_router.lookahead", "step_router.report",
    "step_router.verify", "step_router.telemetry", "step_router.identity",
    "step_router.semantic_evaluation",
}
REQUIRED = {"step_router", "step_router.__main__"}
CASES = (
    ("top_help", ["--help"], 0, FORBIDDEN | {"step_router.experiment"}, REQUIRED),
    ("router_help", ["router", "--help"], 0, FORBIDDEN, REQUIRED | {"step_router.router", "step_router.env", "step_router.settings"}),
    ("router_start", ["router", "start", "--container-name", "step-router-cli-test"], 2, FORBIDDEN, REQUIRED | {"step_router.router", "step_router.env", "step_router.settings"}),
    ("router_start_messages", ["router", "start", "--profile", "messages", "--container-name", "step-router-cli-test"], 2, FORBIDDEN, REQUIRED | {"step_router.router", "step_router.env", "step_router.settings"}),
    ("router_stop", ["router", "stop", "--container-name", "step-router-cli-test"], 0, FORBIDDEN, REQUIRED | {"step_router.router", "step_router.env", "step_router.settings"}),
    ("router_status", ["router", "status", "--container-name", "step-router-cli-test"], 0, FORBIDDEN, REQUIRED | {"step_router.router", "step_router.env", "step_router.settings"}),
    ("router_validate", ["router", "validate"], 0, FORBIDDEN, REQUIRED | {"step_router.router", "step_router.env", "step_router.settings"}),
    ("router_validate_messages", ["router", "validate", "--profile", "messages"], 0, FORBIDDEN, REQUIRED | {"step_router.router", "step_router.env", "step_router.settings"}),
    ("decide", ["decide", "--prompt", "100", "--complexity", "0.5"], 0, FORBIDDEN - {"step_router.experiment"}, REQUIRED | {"step_router.experiment"}),
    ("demo", ["demo", "--out", "{out}"], 0, FORBIDDEN - {"step_router.experiment", "step_router.report"}, REQUIRED | {"step_router.experiment", "step_router.report"}),
    (
        "code_help", ["code", "--help"], 0, FORBIDDEN,
        REQUIRED | {"step_router.launcher", "step_router.step_code", "step_router.env", "step_router.settings"},
    ),
    (
        "code_stop", ["code", "stop"], 0, FORBIDDEN,
        REQUIRED | {
            "step_router.launcher", "step_router.step_code", "step_router.service",
            "step_router.router", "step_router.env", "step_router.settings",
        },
    ),
)


def run_cli(argv):
    env = {key: value for key, value in os.environ.items() if not key.startswith(("STEP_", "DOCKER_", "VLLM_"))}
    env["STEP_PLAN_API_KEY"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", CHILD, json.dumps(argv)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
    )
    lines = [line for line in result.stdout.splitlines() if line.startswith("RESULT:")]
    payload = json.loads(lines[-1][7:]) if lines else None
    return result, payload


class CliImportBoundaryTests(unittest.TestCase):
    def test_command_boundaries_and_exit_codes(self):
        with tempfile.TemporaryDirectory() as out:
            for name, argv, expected_code, forbidden, required in CASES:
                with self.subTest(command=name):
                    command = [out if item == "{out}" else item for item in argv]
                    result, payload = run_cli(command)
                    self.assertEqual(result.returncode, expected_code, result.stderr)
                    self.assertIsNotNone(payload, result.stdout + result.stderr)
                    self.assertEqual(payload["code"], expected_code)
                    for phase in ("loaded_import", "loaded_main"):
                        self.assertFalse(forbidden & set(payload[phase]), (name, phase, payload[phase]))
                    self.assertFalse(required - set(payload["loaded_import"] + payload["loaded_main"]))

    def test_top_level_help_preserves_argparse_contract(self):
        result = subprocess.run(
            [sys.executable, "-m", "step_router", "--help"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for text in (
            "Step Router | cache-aware routing lab", "{demo,smoke,probe}",
            "--size-k {1,8,16,32,64}", "--target {direct,router,both}",
            "--policies", "--live", "--out OUT",
        ):
            self.assertIn(text, result.stdout)

    def test_code_help_does_not_import_service_or_router(self):
        result, payload = run_cli(["code", "--help"])
        self.assertEqual(result.returncode, 0, result.stderr)
        loaded = set(payload["loaded_import"] + payload["loaded_main"])
        self.assertNotIn("step_router.service", loaded)
        self.assertNotIn("step_router.router", loaded)
        self.assertNotIn("step_router.semantic_evaluation", loaded)


if __name__ == "__main__":
    unittest.main()
