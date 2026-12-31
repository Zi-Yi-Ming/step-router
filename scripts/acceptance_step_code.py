#!/usr/bin/env python3
"""Bounded real Step Code CLI + local loopback mock acceptance entry.

This entry runs the production ``sr`` launcher (``scripts/sr.py``) against the
installed Step Code CLI and a local Messages mock. It never uses Docker, the
real Step Plan service, the user's ``~/.stepcode``, or the product's default
configuration directory.

Budgets are enforced (CLI invocations, mock requests, wall clock). A failed
preflight aborts before any subprocess is started. Every check is recorded with
an explicit status (pass/fail/skip/info) in the optional JSON report.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from step_router import launcher, step_code  # noqa: E402
from scripts import process_tree  # noqa: E402

run_managed = process_tree.run_managed

SR_SCRIPT = ROOT / "scripts" / "sr.py"
MOCK_SCRIPT = ROOT / "scripts" / "mock_step_plan.py"
LAUNCHER_MODULE = ROOT / "step_router" / "launcher.py"
DEFAULT_MAX_CLI = 24
DEFAULT_MAX_REQUESTS = 20
DEFAULT_BUDGET_SECONDS = 900.0
MOCK_START_TIMEOUT = 20.0
CALL_TIMEOUT = 60.0
CLEANUP_TIMEOUT = 5.0
MAX_OUTPUT_BYTES = 1024 * 1024
EXPECTED_REQUEST_PATH = "/v1/messages"
EXPECTED_MODEL_ENTRIES = {
    ("step-router-local", "step-router"),
    ("step-router-local", "step-5-explicit"),
    ("step-router-local", "step-3.7-flash-explicit"),
}
SYNTHETIC_LEGACY = '{"step": {"type": "api_key", "key": "synthetic-legacy-credential"}}'
REQUIRED_CHECKS = (
    "B1.help", "B1.models",
    "B2.request_model", "B2.output",
    "B3.request_model", "B3.history",
    "B4.override_model", "B4.restored_model", "B4.history",
    "B5.auto_model", "B5.restored_auto",
    "B6.step5_model", "B6.restored_step5",
    "B7.session_model", "B7.session_history", "B7.path_rejected",
    "B8.dash_model", "B8.nested_model", "B8.dash_continue", "B8.nested_continue",
    "B8.project_isolation",
    "B9.doctor_ready", "B9.no_migration", "B9.config_unchanged",
    "B10.tool_result", "B10.final_output",
)


class BudgetExceeded(RuntimeError):
    pass


class AcceptanceFailed(RuntimeError):
    pass


@dataclass
class Check:
    name: str
    status: str
    detail: str = ""


class Report:
    def __init__(self) -> None:
        self.run_id = uuid.uuid4().hex
        self.checks: list[Check] = []
        self.failures: list[str] = []
        self.fail_fast = False
        self.levels = {
            "real_cli": True,
            "mock_upstream": True,
            "direct_http": False,
            "docker": False,
            "interactive_tty": False,
            "real_step_plan": False,
        }
        self.metadata: dict = {}

    def check(self, name: str, condition: bool, detail: str = "") -> bool:
        status = "pass" if condition else "fail"
        self.checks.append(Check(name, status, detail))
        if not condition:
            self.failures.append(f"{name}: {detail}")
            if self.fail_fast:
                raise AcceptanceFailed(f"{name}: {detail}")
        return bool(condition)

    def stop_on_failure(self, name: str, condition: bool, detail: str = "") -> bool:
        passed = self.check(name, condition, detail)
        if not passed:
            raise AcceptanceFailed(f"{name}: {detail}")
        return passed

    def skip(self, name: str, reason: str = "") -> None:
        self.checks.append(Check(name, "skip", reason))

    def info(self, name: str, detail: str = "") -> None:
        self.checks.append(Check(name, "info", detail))

    def mark_missing(self, names: tuple[str, ...]) -> list[str]:
        present = {check.name for check in self.checks}
        missing = [name for name in names if name not in present]
        for name in missing:
            self.skip(name, "not executed")
        return missing

    def to_dict(self) -> dict:
        return {
            "schema": 1,
            "run_id": self.run_id,
            "levels": self.levels,
            "metadata": self.metadata,
            "checks": [{"name": c.name, "status": c.status, "detail": c.detail} for c in self.checks],
            "failures": list(self.failures),
        }

    def exit_code(self, *, incomplete: bool = False) -> int:
        if self.failures:
            return 1
        if incomplete:
            return 2
        return 0


def build_child_env(
    base_env: dict[str, str],
    extra: dict[str, str] | None = None,
    remove: tuple[str, ...] = (),
) -> dict[str, str]:
    """Merge overrides, then remove the named keys from the final environment."""
    env = dict(base_env)
    if extra:
        env.update(extra)
    for name in remove:
        env.pop(name, None)
    return env


def controlled_base_env(fake_home: Path, product_home: Path, mock_port: int, cli_path: Path) -> dict[str, str]:
    env = {
        key: value for key, value in os.environ.items()
        if not key.startswith(("STEP_", "STEPCODE_", "STEPTHESIS_", "STEPFUN_", "STEPCLI_")) and key != "AI_AGENT"
    }
    overrides = {
        "HOME": str(fake_home),
        "USERPROFILE": str(fake_home),
        "STEP_ROUTER_HOME": str(product_home),
        "STEP_ROUTER_CODE_ENDPOINT": f"http://127.0.0.1:{mock_port}/v1",
        "STEP_ROUTER_STEP_CLI": str(cli_path),
        "STEP_ROUTER_DISABLE_ENV_FILES": "1",
        "HTTP_PROXY": "http://127.0.0.1:1",
        "HTTPS_PROXY": "http://127.0.0.1:1",
        "NO_PROXY": "127.0.0.1,localhost,::1",
        "no_proxy": "127.0.0.1,localhost,::1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    return build_child_env(env, overrides, remove=("STEP_PLAN_API_KEY",))


def resolve_cli(env: dict[str, str], explicit: str | None = None) -> Path | None:
    if explicit:
        candidate = Path(explicit)
        return candidate if candidate.exists() else None
    override = env.get("STEP_ROUTER_STEP_CLI", "").strip()
    if override:
        candidate = Path(override)
        return candidate if candidate.exists() else None
    found = shutil.which("step", path=env.get("PATH"))
    if found:
        return Path(found)
    home = Path(env.get("USERPROFILE") or env.get("HOME") or Path.home())
    for candidate in (home / ".stepcode" / "bin" / "step.exe", home / ".stepcode" / "bin" / "step"):
        if candidate.exists():
            return candidate
    return None


def preflight(env: dict[str, str], cli_path: Path | None, product_home: Path) -> list[str]:
    """Pure checks; performs no subprocess calls and no writes."""
    problems: list[str] = []
    if cli_path is None or not Path(cli_path).exists():
        problems.append("Step Code CLI not found; pass --cli or set STEP_ROUTER_STEP_CLI")
    for required in (SR_SCRIPT, MOCK_SCRIPT, LAUNCHER_MODULE):
        if not required.exists():
            problems.append(f"missing required file: {required}")
    if env.get("STEP_PLAN_API_KEY", "").strip():
        problems.append("acceptance environment must not carry STEP_PLAN_API_KEY")
    if launcher.env_files_enabled(env):
        problems.append("STEP_ROUTER_DISABLE_ENV_FILES must be enabled for controlled acceptance")
    if (product_home / ".env").exists():
        problems.append("temporary product home unexpectedly contains .env")
    try:
        router_env = launcher.router_environment(env, product_home, read_env_files=launcher.env_files_enabled(env))
    except ValueError as exc:
        problems.append(f"invalid router environment: {exc}")
    else:
        if router_env.get("STEP_PLAN_API_KEY", "").strip():
            problems.append("router credential must stay empty during acceptance")
    return problems


def read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_model_entries(output: str) -> set[tuple[str, str]]:
    entries: set[tuple[str, str]] = set()
    for line in output.splitlines():
        columns = line.strip().split()
        if len(columns) >= 2 and columns[0] and columns[1]:
            entries.add((columns[0], columns[1]))
    pattern = re.compile(r"(?<![\w.-])([A-Za-z0-9._-]+)\s*/\s*([A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*)")
    entries.update(pattern.findall(output))
    return entries


def find_session_id_by_marker(sessions_root: Path, marker: str) -> str | None:
    if not sessions_root.is_dir():
        return None
    for path in sorted(sessions_root.rglob("*.jsonl")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if marker not in text:
            continue
        for line in text.splitlines():
            try:
                header = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(header, dict) and header.get("type") == "session" and isinstance(header.get("id"), str):
                return header["id"]
            break
    return None


class Budget:
    def __init__(self, max_cli: int, max_requests: int, seconds: float) -> None:
        self.max_cli = max_cli
        self.max_requests = max_requests
        self.started = time.monotonic()
        self.deadline = self.started + seconds
        self.cli_calls = 0
        self.mock_requests = 0

    def remaining(self) -> float:
        return self.deadline - time.monotonic()

    def consume_cli(self) -> None:
        if self.cli_calls >= self.max_cli:
            raise BudgetExceeded(f"CLI invocation budget exhausted ({self.max_cli})")
        if self.remaining() <= 0:
            raise BudgetExceeded("wall-clock budget exhausted")
        self.cli_calls += 1

    def consume_requests(self, count: int) -> None:
        self.mock_requests += count
        if self.mock_requests > self.max_requests:
            raise BudgetExceeded(f"mock request budget exhausted ({self.max_requests})")

    def summary(self) -> dict:
        return {
            "cli_calls": self.cli_calls,
            "max_cli": self.max_cli,
            "mock_requests": self.mock_requests,
            "max_requests": self.max_requests,
            "elapsed_seconds": round(time.monotonic() - self.started, 2),
        }


def _write_report(report: Report, report_path: Path | None) -> Path | None:
    if report_path is None:
        return None
    report_path.parent.mkdir(parents=True, exist_ok=True)
    actual_path = report_path
    if actual_path.exists():
        actual_path = report_path.with_name(f"{report_path.stem}.{report.run_id}{report_path.suffix}")
    report.metadata["report_path"] = str(actual_path)
    payload = json.dumps(report.to_dict(), ensure_ascii=False, indent=2)
    with actual_path.open("x", encoding="utf-8") as handle:
        handle.write(payload)
    return actual_path


def _stop_process(process: process_tree.ManagedProcess) -> process_tree.ManagedProcessResult:
    return process.close()


def _start_mock(temp: Path, report: Report) -> tuple[process_tree.ManagedProcess, int, Path]:
    record = temp / "mock.jsonl"
    port_file = temp / "mock.port"
    process = process_tree.start_managed_process(
        [
            sys.executable, str(MOCK_SCRIPT),
            "--port", "0", "--port-file", str(port_file), "--record", str(record),
            "--simulate-router-upstream", "--max-requests", str(report.metadata.get("max_requests", DEFAULT_MAX_REQUESTS)),
        ],
        capture_output=False, cleanup_timeout=CLEANUP_TIMEOUT,
    )
    try:
        deadline = time.monotonic() + float(report.metadata.get("mock_start_timeout", MOCK_START_TIMEOUT))
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError("mock process exited before becoming ready")
            if port_file.exists():
                text = port_file.read_text(encoding="utf-8").strip()
                if text.isdigit():
                    return process, int(text), record
            time.sleep(0.05)
        raise RuntimeError("mock did not report its port in time")
    except BaseException:
        try:
            _stop_process(process)
        except Exception as cleanup_exc:
            report.check("mock.cleanup", False, f"{type(cleanup_exc).__name__}: {cleanup_exc}")
        raise


def _read_mock_stats(mock_port: int) -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"http://127.0.0.1:{mock_port}/stats", timeout=CLEANUP_TIMEOUT) as response:
        payload = json.load(response)
    if not isinstance(payload, dict):
        raise ValueError("mock /stats did not return a JSON object")
    return payload


def _verify_mock_stats(report: Report, mock_port: int, record_path: Path) -> None:
    try:
        stats = _read_mock_stats(mock_port)
    except Exception as exc:
        report.metadata["mock_stats_error"] = f"{type(exc).__name__}: {exc}"
        report.check("mock.stats", False, report.metadata["mock_stats_error"])
        return
    report.metadata["mock_stats"] = stats
    try:
        row_count = len(read_records(record_path))
    except Exception as exc:
        report.metadata["mock_record_error"] = f"{type(exc).__name__}: {exc}"
        report.check("mock.stats", False, report.metadata["mock_record_error"])
        return
    accepted = stats.get("accepted_requests")
    rejected = stats.get("rejected_requests")
    valid = type(accepted) is int and type(rejected) is int
    passed = valid and accepted == row_count and rejected == 0
    report.check(
        "mock.stats", passed,
        f"accepted={accepted}, rejected={rejected}, mock.jsonl rows={row_count}",
    )


def run_acceptance(args: argparse.Namespace) -> int:
    report = Report()
    report_path = Path(args.report) if args.report else None
    budget = Budget(args.max_cli, args.max_requests, args.budget_seconds)
    report.metadata["max_requests"] = args.max_requests
    report.metadata["mock_start_timeout"] = min(MOCK_START_TIMEOUT, max(0.1, budget.remaining()))
    cli = resolve_cli(dict(os.environ), args.cli)
    with tempfile.TemporaryDirectory(prefix="sr-acceptance-") as tmp:
        temp = Path(tmp)
        fake_home = temp / "fake-home"
        legacy = fake_home / ".stepcode" / "auth.json"
        legacy.parent.mkdir(parents=True)
        legacy.write_text(SYNTHETIC_LEGACY, encoding="utf-8")
        legacy_before = legacy.read_bytes()
        product_home = temp / "router-home"
        main_project = temp / "项目 A with space"
        project_b = temp / "project-b"
        collide = temp / "collide"
        project_dash = collide / "foo-bar"
        project_nested = collide / "foo" / "bar"
        for project in (main_project, project_b, project_dash, project_nested):
            project.mkdir(parents=True)
        (main_project / "note.txt").write_text("synthetic note for the tool loop\n", encoding="utf-8")

        # Preflight uses the controlled environment (no .env fallback, no key).
        probe_env = controlled_base_env(fake_home, product_home, 0, cli or temp / "missing-step")
        problems = preflight(probe_env, cli, product_home)
        if problems:
            for index, problem in enumerate(problems, start=1):
                report.check(f"preflight.{index}", False, problem)
            print("PRECHECK FAILED:")
            for problem in problems:
                print(f"  - {problem}")
            report.mark_missing(REQUIRED_CHECKS)
            written_report = _write_report(report, report_path)
            if written_report is not None:
                print(f"Report: {written_report}")
            return 2

        mock_process = None
        mock_port = None
        record_path = None
        sessions_root = product_home / "step-code" / "agent" / "sessions"
        try:
            if budget.remaining() <= 0:
                raise BudgetExceeded("wall-clock budget exhausted")
            report.metadata["mock_start_timeout"] = min(MOCK_START_TIMEOUT, max(0.1, budget.remaining()))
            mock_process, mock_port, record_path = _start_mock(temp, report)
            base_env = controlled_base_env(fake_home, product_home, mock_port, cli)
            report.fail_fast = True

            def invoke(command: list[str], cwd: Path, env: dict[str, str], *, case: str,
                       expect_requests: int, expect_returncode: int = 0):
                budget.consume_cli()
                before = len(read_records(record_path))
                try:
                    result = run_managed(
                        command, cwd=str(cwd), env=env,
                        timeout=min(CALL_TIMEOUT, max(0.1, budget.remaining())),
                        cleanup_timeout=CLEANUP_TIMEOUT, max_output_bytes=MAX_OUTPUT_BYTES,
                        encoding="utf-8", errors="replace",
                    )
                except (OSError, subprocess.SubprocessError, process_tree.ProcessTreeError) as exc:
                    report.check(f"{case}.exit", False, f"{type(exc).__name__}: {exc}")
                    raise AcceptanceFailed(f"{case}.exit") from exc
                report.metadata.setdefault("process_results", {})[case] = {
                    "returncode": result.returncode,
                    "timed_out": result.timed_out,
                    "output_truncated": result.output_truncated,
                    "cleanup_error": result.cleanup_error,
                }
                exit_ok = not result.timed_out and result.returncode == expect_returncode
                exit_detail = (
                    "timed out" if result.timed_out
                    else result.stderr.strip()[-300:] or f"exit code {result.returncode}"
                )
                fail_fast = report.fail_fast
                report.fail_fast = False
                try:
                    report.check(f"{case}.exit", exit_ok, exit_detail)
                    report.check(f"{case}.cleanup", not result.cleanup_error, result.cleanup_error)
                    if result.timed_out:
                        report.info(f"{case}.timed_out", "true")
                    if result.output_truncated:
                        report.info(f"{case}.output_truncated", "true")
                finally:
                    report.fail_fast = fail_fast
                if not exit_ok or result.cleanup_error:
                    raise AcceptanceFailed(f"{case}.exit" if not exit_ok else f"{case}.cleanup")
                new_records = read_records(record_path)[before:]
                budget.consume_requests(len(new_records))
                report.check(f"{case}.request_count", len(new_records) == expect_requests,
                             f"expected {expect_requests} mock requests, got {len(new_records)}")
                return result, new_records

            def run_sr(cwd: Path, sr_args: list[str], *, case: str, expect_requests: int = 1,
                       expect_model: str, expect_returncode: int = 0,
                       env: dict[str, str] | None = None):
                result, new_records = invoke(
                    [sys.executable, str(SR_SCRIPT), *sr_args], cwd,
                    env if env is not None else base_env,
                    case=case, expect_requests=expect_requests, expect_returncode=expect_returncode,
                )
                if new_records:
                    paths = {row.get("path") for row in new_records}
                    report.check(f"{case}.paths", paths == {EXPECTED_REQUEST_PATH}, str(sorted(paths)))
                    models = {row.get("model") for row in new_records}
                    report.check(f"{case}.request_model", models == {expect_model}, str(sorted(models)))
                return result, new_records

            def run_cli(cwd: Path, cli_args: list[str], env: dict[str, str], *, case: str):
                return invoke(
                    [str(cli), *cli_args], cwd, env, case=case, expect_requests=0,
                )

            # B1: help, isolated provider discovery and model aliases.
            version_paths = step_code.product_paths(temp / "version-home")
            step_code.ensure_config(version_paths, base_env["STEP_ROUTER_CODE_ENDPOINT"])
            version_env = step_code.build_cli_env(
                base_env, version_paths, session_dir=step_code.session_dir_for_cwd(version_paths, main_project),
            )
            version_result, _ = run_cli(main_project, ["--version"], version_env, case="B1.version")
            version = next((
                line.strip() for line in version_result.stdout.splitlines()
                if re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z._+-]{0,40}", line.strip())
            ), None)
            report.check("B1.version_value", version is not None, version_result.stdout.strip()[-100:])
            report.metadata["cli_version"] = version
            report.metadata["cli_path"] = str(cli)
            result, records = run_sr(main_project, ["--help"], case="B1.help", expect_requests=0,
                                     expect_model="step-router")
            report.check("B1.help", result.returncode == 0 and "Step Router launcher (sr)" in result.stdout,
                         result.stdout.strip()[:80] or result.stderr.strip()[-200:])
            list_paths = step_code.product_paths(product_home)
            step_code.ensure_config(list_paths, base_env["STEP_ROUTER_CODE_ENDPOINT"])
            list_env = step_code.build_cli_env(
                base_env, list_paths,
                session_dir=step_code.session_dir_for_cwd(list_paths, main_project),
            )
            list_result, _ = run_cli(main_project, ["--list-models"], list_env, case="B1.models")
            missing_entries = sorted(EXPECTED_MODEL_ENTRIES - parse_model_entries(list_result.stdout))
            report.check(
                "B1.models", not missing_entries,
                "missing provider/model entries: " + ", ".join(f"{provider}/{model}" for provider, model in missing_entries)
                if missing_entries else list_result.stdout[-300:],
            )

            # B2: new automatic-routing session; mock reports an upstream model.
            result, records = run_sr(main_project, ["--print", "R1_B2_MARKER auto session [MOCK_TEXT]"],
                                     case="B2", expect_model="step-router")
            report.check("B2.exit", result.returncode == 0, result.stderr[-300:])
            if records:
                record = records[-1]
                report.check("B2.response_model", record["response_model"] == "mock-step-5",
                             str(record.get("response_model")))
            report.check("B2.output", bool(result.stdout.strip()), result.stdout.strip()[:100])
            auto_session_id = find_session_id_by_marker(sessions_root, "R1_B2_MARKER")

            # B3: auto session restore stays automatic despite the upstream response model.
            result, records = run_sr(main_project, ["-c", "--print", "R1_B3_FOLLOWUP [MOCK_TEXT]"],
                                     case="B3", expect_model="step-router")
            report.check("B3.exit", result.returncode == 0, result.stderr[-300:])
            if records:
                record = records[-1]
                text = json.dumps(record["body"].get("messages", []), ensure_ascii=False)
                report.check("B3.history", "R1_B2_MARKER" in text and "R1_B3_FOLLOWUP" in text, "")
            report.check("B3.output", bool(result.stdout.strip()), result.stdout.strip()[:100])

            # B4: explicit override to Flash persists across a later bare -c.
            result, records = run_sr(main_project, ["-c", "--model", "flash", "--print", "R1_B4_OVERRIDE [MOCK_TEXT]"],
                                     case="B4.override", expect_model="step-3.7-flash-explicit")
            report.check("B4.exit", result.returncode == 0, result.stderr[-300:])
            if records:
                record = records[-1]
                text = json.dumps(record["body"].get("messages", []), ensure_ascii=False)
                report.check("B4.override_model", record["model"] == "step-3.7-flash-explicit", str(record["model"]))
                report.check("B4.response_model", record["response_model"] == "mock-flash",
                             str(record.get("response_model")))
                report.check("B4.history", "R1_B2_MARKER" in text, "")
            result, records = run_sr(main_project, ["-c", "--print", "R1_B4_AFTER [MOCK_TEXT]"],
                                     case="B4.restored", expect_model="step-3.7-flash-explicit")
            if records:
                record = records[-1]
                text = json.dumps(record["body"].get("messages", []), ensure_ascii=False)
                report.check("B4.restored_model", record["model"] == "step-3.7-flash-explicit", str(record["model"]))
                report.check("B4.after_history", "R1_B4_OVERRIDE" in text, "")

            # B5: explicit switch back to auto persists.
            result, records = run_sr(main_project, ["-c", "--model", "auto", "--print", "R1_B5_AUTO [MOCK_TEXT]"],
                                     case="B5.auto", expect_model="step-router")
            if records:
                text = json.dumps(records[-1]["body"].get("messages", []), ensure_ascii=False)
                report.check("B5.auto_model", records[-1]["model"] == "step-router", str(records[-1]["model"]))
                report.check("B5.auto_history", "R1_B4_AFTER" in text and "R1_B5_AUTO" in text, "")
            result, records = run_sr(main_project, ["-c", "--print", "R1_B5_AFTER [MOCK_TEXT]"],
                                     case="B5.restored", expect_model="step-router")
            if records:
                text = json.dumps(records[-1]["body"].get("messages", []), ensure_ascii=False)
                report.check("B5.restored_auto", records[-1]["model"] == "step-router", str(records[-1]["model"]))
                report.check("B5.restored_history", "R1_B5_AUTO" in text and "R1_B5_AFTER" in text, "")

            # B6: fixed Step 5 session restores Step 5.
            result, records = run_sr(main_project, ["--model", "step5", "--print", "R1_B6_STEP5 [MOCK_TEXT]"],
                                     case="B6.step5", expect_model="step-5-explicit")
            if records:
                record = records[-1]
                report.check("B6.step5_model", record["model"] == "step-5-explicit", str(record["model"]))
                report.check("B6.response_model", record["response_model"] == "mock-step-5",
                             str(record.get("response_model")))
            result, records = run_sr(main_project, ["-c", "--print", "R1_B6_AFTER [MOCK_TEXT]"],
                                     case="B6.restored", expect_model="step-5-explicit")
            if records:
                record = records[-1]
                text = json.dumps(record["body"].get("messages", []), ensure_ascii=False)
                report.check("B6.restored_step5", record["model"] == "step-5-explicit", str(record["model"]))
                report.check("B6.history", "R1_B6_STEP5" in text, "")

            # B7: exact session id restores that session's model and history; paths are rejected.
            result, records = run_sr(main_project, ["--model", "flash", "--print", "R1_B7_FLASH [MOCK_TEXT]"],
                                     case="B7.flash", expect_model="step-3.7-flash-explicit")
            if auto_session_id:
                result, records = run_sr(
                    main_project, ["--session", auto_session_id, "--print", "R1_B7_SESSION [MOCK_TEXT]"],
                    case="B7.session", expect_model="step-router",
                )
                report.check("B7.exit", result.returncode == 0, result.stderr[-300:])
                if records:
                    record = records[-1]
                    text = json.dumps(record["body"].get("messages", []), ensure_ascii=False)
                    report.check("B7.session_model", record["model"] == "step-router", str(record["model"]))
                    report.check(
                        "B7.session_history",
                        "R1_B2_MARKER" in text and "R1_B3_FOLLOWUP" in text
                        and "R1_B6_STEP5" not in text and "R1_B7_FLASH" not in text,
                        "",
                    )
            else:
                report.check("B7.session_lookup", False, "auto session id not found")
            result, records = run_sr(main_project, ["--session", "./outside.jsonl", "--print", "x"],
                                     case="B7.path", expect_requests=0, expect_model="step-router",
                                     expect_returncode=2)
            report.check("B7.path_rejected", result.returncode == 2 and "not a file path" in result.stderr,
                         result.stderr.strip()[-160:])

            # B8: colliding legacy directory encodings stay isolated.
            result, records = run_sr(project_dash, ["--model", "step5", "--print", "R1_B8_DASH_STEP5 [MOCK_TEXT]"],
                                     case="B8.dash", expect_model="step-5-explicit")
            if records:
                report.check("B8.dash_model", records[-1]["model"] == "step-5-explicit", str(records[-1]["model"]))
            result, records = run_sr(project_nested, ["--model", "flash", "--print", "R1_B8_NESTED_FLASH [MOCK_TEXT]"],
                                     case="B8.nested", expect_model="step-3.7-flash-explicit")
            if records:
                report.check("B8.nested_model", records[-1]["model"] == "step-3.7-flash-explicit", str(records[-1]["model"]))
            result, records = run_sr(project_dash, ["-c", "--print", "R1_B8_DASH_CONTINUE [MOCK_TEXT]"],
                                     case="B8.dash_continue", expect_model="step-5-explicit")
            if records:
                record = records[-1]
                text = json.dumps(record["body"].get("messages", []), ensure_ascii=False)
                report.check(
                    "B8.dash_continue",
                    record["model"] == "step-5-explicit" and "R1_B8_DASH_STEP5" in text
                    and "R1_B8_NESTED_FLASH" not in text,
                    str(record["model"]),
                )
            result, records = run_sr(project_nested, ["-c", "--print", "R1_B8_NESTED_CONTINUE [MOCK_TEXT]"],
                                     case="B8.nested_continue", expect_model="step-3.7-flash-explicit")
            if records:
                record = records[-1]
                text = json.dumps(record["body"].get("messages", []), ensure_ascii=False)
                report.check(
                    "B8.nested_continue",
                    record["model"] == "step-3.7-flash-explicit" and "R1_B8_NESTED_FLASH" in text
                    and "R1_B8_DASH_STEP5" not in text,
                    str(record["model"]),
                )
            result, records = run_sr(project_b, ["-c", "--print", "R1_B8_B_ISOLATION [MOCK_TEXT]"],
                                     case="B8.isolation", expect_model="step-router")
            if records:
                record = records[-1]
                text = json.dumps(record["body"].get("messages", []), ensure_ascii=False)
                report.check(
                    "B8.project_isolation",
                    record["model"] == "step-router"
                    and all(marker not in text for marker in ("R1_B2_MARKER", "R1_B8_DASH_STEP5", "R1_B8_NESTED_FLASH")),
                    str(record["model"]),
                )

            # B9: doctor with a synthetic HOME and legacy auth fixture.
            config_before = (product_home / "step-code" / "step-router.config.json").read_bytes()
            result, records = run_sr(main_project, ["doctor", "--json"], case="B9.doctor",
                                     expect_requests=0, expect_model="step-router")
            report.check("B9.exit", result.returncode == 0, result.stderr[-300:])
            try:
                payload = json.loads(result.stdout)
            except json.JSONDecodeError:
                payload = {}
            report.check("B9.doctor_ready", payload.get("ready") is True, json.dumps(payload.get("blockers")))
            auth_path = product_home / "step-code" / "auth.json"
            try:
                auth = json.loads(auth_path.read_text(encoding="utf-8")) if auth_path.exists() else {}
            except json.JSONDecodeError:
                auth = {}
            report.check(
                "B9.no_migration",
                legacy.read_bytes() == legacy_before and "step" not in auth
                and not (temp / "migrated.marker").exists(),
                "",
            )
            report.check(
                "B9.config_unchanged",
                (product_home / "step-code" / "step-router.config.json").read_bytes() == config_before,
                "",
            )

            # B10: tool protocol with a restricted read-only tool.
            result, records = run_sr(
                main_project, ["--print", "--tools", "read", "[MOCK_TOOL] read note.txt"],
                case="B10", expect_requests=2, expect_model="step-router",
            )
            report.check("B10.exit", result.returncode == 0, result.stderr[-300:])
            report.check("B10.final_output", "mock tool result received" in result.stdout, result.stdout.strip()[:120])
            if len(records) == 2:
                second = records[1]
                messages = second["body"].get("messages", [])
                tool_uses = [b for m in messages if m.get("role") == "assistant" and isinstance(m.get("content"), list)
                             for b in m["content"] if b.get("type") == "tool_use"]
                tool_results = [b for m in messages if m.get("role") == "user" and isinstance(m.get("content"), list)
                                for b in m["content"] if b.get("type") == "tool_result"]
                report.check(
                    "B10.tool_result",
                    len(tool_uses) == 1 and tool_uses[0].get("id") == "call_mock_1"
                    and len(tool_results) == 1 and tool_results[0].get("tool_use_id") == "call_mock_1"
                    and tool_results[0].get("is_error") is True,
                    json.dumps([{k: b.get(k) for k in ("tool_use_id", "is_error")} for b in tool_results]),
                )
            else:
                report.check("B10.request_count", False, f"expected 2 requests, got {len(records)}")

        except BudgetExceeded as exc:
            report.fail_fast = False
            report.check("budget", False, str(exc))
        except AcceptanceFailed:
            pass
        except (Exception, KeyboardInterrupt) as exc:
            report.fail_fast = False
            report.check("acceptance.error", False, f"{type(exc).__name__}: {exc}")
        finally:
            report.fail_fast = False
            if mock_process is not None:
                if mock_port is not None and record_path is not None:
                    _verify_mock_stats(report, mock_port, record_path)
                try:
                    mock_result = _stop_process(mock_process)
                except Exception as exc:
                    report.check("cleanup", False, f"{type(exc).__name__}: {exc}")
                else:
                    report.check("mock.exit", mock_result.returncode is not None,
                                 f"return code {mock_result.returncode}")
                    report.check("mock.cleanup", not mock_result.cleanup_error, mock_result.cleanup_error)
            report.metadata["budget"] = budget.summary()
            report.metadata["mock_request_limit_enforcement"] = "hard"
            report.metadata["mock_request_budget_enforcement"] = "post-run statistics"
            report.metadata["mock_port"] = mock_port
            report.metadata["session_files"] = [
                str(path.relative_to(sessions_root)) for path in sorted(sessions_root.rglob("*.jsonl"))
            ] if sessions_root.is_dir() else []
            if record_path is not None and record_path.exists():
                try:
                    rows = read_records(record_path)
                except Exception as exc:
                    report.metadata["mock_record_error"] = f"{type(exc).__name__}: {exc}"
                else:
                    report.metadata["mock_paths"] = sorted({row.get("path") for row in rows})
                    report.metadata["request_models"] = sorted({row.get("model") for row in rows})
                    report.metadata["response_models"] = sorted({row.get("response_model") for row in rows})

        missing = report.mark_missing(REQUIRED_CHECKS)
        incomplete = bool(missing)
        written_report = _write_report(report, report_path)
        print("Step Router acceptance (real CLI + local mock)")
        print()
        for check in report.checks:
            marker = {"pass": "[PASS]", "fail": "[FAIL]", "skip": "[SKIP]", "info": "[INFO]"}.get(check.status, "[----]")
            print(f"{marker} {check.name}" + (f" - {check.detail}" if check.detail else ""))
        print()
        if report.failures:
            print(f"FAILED: {len(report.failures)} check(s)")
        elif incomplete:
            print(f"INCOMPLETE: {len(missing)} check(s) not executed")
        else:
            print("ALL CHECKS PASSED")
        if report.metadata.get("budget"):
            print("Budget:", json.dumps(report.metadata["budget"]))
        if written_report is not None:
            print(f"Report: {written_report}")
        return report.exit_code(incomplete=incomplete)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bounded real Step Code CLI + local mock acceptance")
    parser.add_argument("--cli", default=None, help="path to the Step Code CLI executable")
    parser.add_argument("--report", default=None, help="optional JSON report path")
    parser.add_argument("--max-cli", type=int, default=DEFAULT_MAX_CLI)
    parser.add_argument("--max-requests", type=int, default=DEFAULT_MAX_REQUESTS)
    parser.add_argument("--budget-seconds", type=float, default=DEFAULT_BUDGET_SECONDS)
    args = parser.parse_args(argv)
    if args.max_cli < 0 or args.max_requests < 0 or args.budget_seconds <= 0:
        parser.error("budgets must be non-negative and --budget-seconds must be positive")
    return run_acceptance(args)


if __name__ == "__main__":
    raise SystemExit(main())
