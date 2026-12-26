"""Phase 4D-2: verify lazy CLI imports – forbidden business modules stay out of sys.modules."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
import uuid

HELPER = r"""
import sys, json, os, tempfile, traceback

# Temp-file result so stderr noise (Docker errors, argparse help text) can't
# corrupt the JSON payload.
fd, result_path = tempfile.mkstemp(suffix=".json")
os.close(fd)

modules_before = set(sys.modules)
import step_router.__main__ as m
# Capture modules loaded by the import itself (stdlib side-effects only).
modules_after_import = set(sys.modules)

try:
    rc = m.main({argv})
except SystemExit as exc:
    rc = int(exc.code) if exc.code is not None else 0
except Exception as exc:
    traceback.print_exc(file=sys.stderr)
    rc = 1
modules_after_main = set(sys.modules)

# Modules loaded specifically during main() (the lazy-import boundary).
PREFIX = "step_router."
loaded_during_main = sorted(
    (m[len(PREFIX):] if m.startswith(PREFIX) else m)
    for m in (modules_after_main - modules_after_import)
)
loaded_during_import = sorted(
    (m[len(PREFIX):] if m.startswith(PREFIX) else m)
    for m in (modules_after_import - modules_before)
)

result = {
    "returncode": rc,
    "loaded_during_import": loaded_during_import,
    "loaded_during_main": loaded_during_main,
}
with open(result_path, "w", encoding="utf-8") as fh:
    json.dump(result, fh, ensure_ascii=True)
print(result_path, file=sys.stderr, flush=True)
"""

# Business modules that must NOT be loaded for a given command context.
# experiment is allowed for decide/demo; cache/verify are router-only.
FORBIDDEN = {
    "cache", "client", "experiment", "importer",
    "lookahead", "report", "verify",
    "telemetry", "identity", "semantic_evaluation",
}
# --help must not load even experiment (the first lazy-import boundary).
FORBIDDEN_HELP = FORBIDDEN | {"experiment"}
# router legitimately imports env and settings; everything else is forbidden.
FORBIDDEN_ROUTER = FORBIDDEN - {"env", "settings"}

REQUIRED_HELP = {"step_router", "step_router.__main__"}


def _run(argv, env=None):
    """Run the helper in a subprocess and return (rc, loaded_import, loaded_main)."""
    script = HELPER.replace("{argv}", json.dumps(argv))
    r = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
    )
    stderr_lines = r.stderr.strip().splitlines()
    result_path = stderr_lines[-1] if stderr_lines else ""
    if not result_path or not os.path.exists(result_path):
        raise RuntimeError(
            f"Subprocess produced no result file.\n"
            f"rc={r.returncode}\nstderr={r.stderr[:800]!r}\nstdout={r.stdout[:200]!r}"
        )
    with open(result_path, encoding="utf-8") as fh:
        data = json.load(fh)
    os.unlink(result_path)
    return data["returncode"], data["loaded_during_import"], data["loaded_during_main"]


def _isolated_container_name():
    return "step-router-cli-import-" + uuid.uuid4().hex


def _sr_all(loaded_short_names):
    """Reconstruct full step_router module names from the short name list."""
    result = set()
    for m in loaded_short_names:
        if m == "step_router":
            result.add("step_router")          # root package – keep as-is
        elif "." in m:
            result.add(m)                       # already has step_router. prefix
        else:
            result.add("step_router." + m)      # bare name, e.g. "__main__"
    return result


class TestCliImportsHelp(unittest.TestCase):
    """python -m step_router --help must NOT load any business module."""

    def test_help_no_business_modules(self):
        rc, loaded_import, loaded_main = _run(["--help"])
        self.assertEqual(rc, 0)
        # step_router is loaded during the import phase (not main()); combine both.
        loaded_full = _sr_all(loaded_import + loaded_main)
        bad = FORBIDDEN_HELP & {m.rpartition(".")[-1] for m in loaded_full}
        self.assertFalse(bad, f"Forbidden modules loaded by --help: {bad}")
        for req in REQUIRED_HELP:
            self.assertIn(req, loaded_full, f"Expected {req!r} not in loaded set")

    def test_top_level_help_preserves_argparse_contract(self):
        result = subprocess.run(
            [sys.executable, "-m", "step_router", "--help"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Step Router | cache-aware routing lab", result.stdout)
        self.assertIn("{demo,smoke,probe}", result.stdout)
        self.assertIn("--size-k {1,8,16,32,64}", result.stdout)
        self.assertIn("--target {direct,router,both}", result.stdout)
        self.assertIn("--policies", result.stdout)
        self.assertIn("--live", result.stdout)
        self.assertIn("--out OUT", result.stdout)


class TestCliImportsRouterSubcommand(unittest.TestCase):
    """router subcommand must NOT load forbidden non-router business modules."""

    def test_router_help_no_forbidden(self):
        rc, _, loaded = _run(["router", "--help"])
        self.assertEqual(rc, 0)
        loaded_bases = {m.rpartition(".")[-1] for m in loaded}
        bad = FORBIDDEN_ROUTER & loaded_bases
        self.assertFalse(bad, f"Forbidden modules loaded by 'router --help': {bad}")

    def test_router_start_no_forbidden(self):
        env = dict(os.environ, STEP_PLAN_API_KEY="")
        rc, _, loaded = _run(
            ["router", "start", "--container-name", _isolated_container_name()], env=env,
        )
        # rc is non-zero (no Docker); we only care about loaded modules
        loaded_bases = {m.rpartition(".")[-1] for m in loaded}
        bad = FORBIDDEN_ROUTER & loaded_bases
        self.assertFalse(bad, f"Forbidden modules loaded by 'router start': {bad}")

    def test_router_stop_no_forbidden(self):
        _, _, loaded = _run(["router", "stop", "--container-name", _isolated_container_name()])
        loaded_bases = {m.rpartition(".")[-1] for m in loaded}
        bad = FORBIDDEN_ROUTER & loaded_bases
        self.assertFalse(bad, f"Forbidden modules loaded by 'router stop': {bad}")

    def test_router_validate_no_forbidden(self):
        rc, _, loaded = _run(["router", "validate"])
        loaded_bases = {m.rpartition(".")[-1] for m in loaded}
        bad = FORBIDDEN_ROUTER & loaded_bases
        self.assertFalse(bad, f"Forbidden modules loaded by 'router validate': {bad}")

    def test_router_status_no_forbidden(self):
        rc, _, loaded = _run(["router", "status", "--container-name", _isolated_container_name()])
        loaded_bases = {m.rpartition(".")[-1] for m in loaded}
        bad = FORBIDDEN_ROUTER & loaded_bases
        self.assertFalse(bad, f"Forbidden modules loaded by 'router status': {bad}")

    def test_router_required_modules_present(self):
        _, loaded_import, loaded_main = _run(["router", "validate"])
        # Combine both phases – env/settings may load during import or during main().
        loaded_full = _sr_all(loaded_import + loaded_main)
        for req in ("step_router.router", "step_router.env", "step_router.settings"):
            self.assertIn(
                req, loaded_full,
                f"Required module {req!r} not loaded by 'router validate'",
            )


class TestCliImportsNonRouterCommands(unittest.TestCase):
    """decide/demo/smoke/probe must NOT load modules outside their dependency set."""

    def test_decide_no_forbidden(self):
        rc, _, loaded = _run(["decide", "--prompt", "100", "--complexity", "0.5"])
        self.assertEqual(rc, 0)
        loaded_bases = {m.rpartition(".")[-1] for m in loaded}
        # decide legitimately loads experiment; everything else is forbidden.
        bad = (FORBIDDEN - {"experiment"}) & loaded_bases
        self.assertFalse(bad, f"Forbidden modules loaded by 'decide': {bad}")

    def test_decide_required_modules_present(self):
        _, loaded_import, loaded_main = _run(
            ["decide", "--prompt", "100", "--complexity", "0.5"]
        )
        loaded_full = _sr_all(loaded_import + loaded_main)
        for req in ("step_router.experiment", "step_router.__main__"):
            self.assertIn(req, loaded_full, f"Required {req!r} not loaded by 'decide'")

    def test_demo_no_forbidden(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, _, loaded = _run(["demo", "--out", tmp])
        self.assertEqual(rc, 0)
        loaded_bases = {m.rpartition(".")[-1] for m in loaded}
        # demo legitimately loads experiment and report; everything else is forbidden.
        bad = (FORBIDDEN - {"experiment", "report"}) & loaded_bases
        self.assertFalse(bad, f"Forbidden modules loaded by 'demo': {bad}")

    def test_demo_required_modules_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, loaded_import, loaded_main = _run(["demo", "--out", tmp])
        # importer is only needed by the 'report' subcommand, not by demo.
        for req in ("step_router.experiment", "step_router.report",
                    "step_router.__main__"):
            self.assertIn(
                req, _sr_all(loaded_import + loaded_main),
                f"Required {req!r} not loaded by 'demo'",
            )


if __name__ == "__main__":
    unittest.main()
