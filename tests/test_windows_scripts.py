from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from step_router.env import parse_env_file

REPO = Path(__file__).resolve().parents[1]
POWERSHELL = shutil.which("powershell.exe") or shutil.which("powershell")
PWSH = shutil.which("pwsh")
HOSTS = [host for host in (POWERSHELL, PWSH) if host]
SYNTHETIC_KEY = "sk-synthetic-r1-key_0123456789"


def clean_env(**extra: str) -> dict[str, str]:
    # Let each host find its own modules. Windows PowerShell 5.1 cannot load
    # the PowerShell 7 Security module inherited from a pwsh CI step.
    env = {
        key: value for key, value in os.environ.items()
        if not key.startswith(("STEP_", "STEPCODE_")) and key.upper() != "PSMODULEPATH"
    }
    env.update(extra)
    return env


def run_host(host: str, args: list[str], *, env: dict[str, str] | None = None, cwd: Path | None = None, input_text: str | None = None):
    return subprocess.run(
        [host, "-NoProfile", "-ExecutionPolicy", "Bypass", *args],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        env=env or clean_env(), cwd=str(cwd) if cwd else None,
        input=input_text, timeout=120,
    )


def write_harness(directory: Path, script: Path) -> Path:
    """Run a script with a controlled Read-Host stub supplying a synthetic key."""
    harness = directory / "harness.ps1"
    escaped = str(script).replace("'", "''")
    harness.write_text(
        "function global:Read-Host {\n"
        "    param([string]$Prompt, [switch]$AsSecureString)\n"
        "    $value = [System.Environment]::GetEnvironmentVariable('SR_TEST_KEY')\n"
        "    if ($null -eq $value) { $value = '' }\n"
        "    if ($AsSecureString) { return (ConvertTo-SecureString -String $value -AsPlainText -Force) }\n"
        "    return $value\n"
        "}\n"
        "try {\n"
        f"    & '{escaped}' @args\n"
        "    if ($null -ne $LASTEXITCODE -and $LASTEXITCODE -ne 0) { exit $LASTEXITCODE }\n"
        "    exit 0\n"
        "} catch {\n"
        "    [Console]::Error.WriteLine($_.Exception.Message)\n"
        "    exit 1\n"
        "}\n",
        encoding="utf-8-sig",
    )
    return harness


@unittest.skipUnless(os.name == "nt" and HOSTS, "Windows PowerShell hosts are required")
class InitSrCredentialsScriptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.script = REPO / "scripts" / "init_sr_credentials.ps1"
        self.harness = write_harness(self.root, self.script)

    def run_init(self, host: str, key: str, *script_args: str, env_extra: dict[str, str] | None = None):
        env = clean_env(SR_TEST_KEY=key, **(env_extra or {}))
        return run_host(host, ["-File", str(self.harness), *script_args], env=env)

    def test_script_is_ascii_for_windows_powershell_compatibility(self):
        data = self.script.read_bytes()
        self.assertFalse(data.startswith(b"\xef\xbb\xbf"))
        data.decode("ascii")

    def test_parameter_binding_works_on_available_powershell_hosts(self):
        for host in HOSTS:
            with self.subTest(host=Path(host).name):
                product = self.root / f"bind-{Path(host).stem}"
                env = clean_env(SR_TEST_KEY=SYNTHETIC_KEY, STEP_ROUTER_HOME=str(self.root / "env-home"))
                result = run_host(
                    host,
                    ["-File", str(self.harness), "-ProductHome", str(product)],
                    env=env,
                )
                combined = result.stdout + result.stderr
                self.assertNotIn("VariableNotWritable", combined)
                self.assertNotIn("read-only or constant", combined)
                self.assertNotIn("Cannot overwrite variable", combined)
                self.assertEqual(result.returncode, 0, combined)
                self.assertEqual(parse_env_file(product / ".env")["STEP_PLAN_API_KEY"], SYNTHETIC_KEY)
                self.assertFalse((self.root / "env-home").exists())

    def test_writes_key_preserves_other_content_and_crlf(self):
        product = self.root / "产品 目录 with space"
        product.mkdir()
        env_path = product / ".env"
        original = (
            "# 注释 comment\r\n"
            "STEP_PLAN_BASE_URL=https://api.stepfun.com/step_plan/v1\r\n"
            "STEP5_MODEL_ID=step-5\r\n"
            "STEP_PLAN_API_KEY=old-key\r\n"
            "  STEP_PLAN_API_KEY = duplicate-old\r\n"
            "OTHER=keep-me\r\n"
        )
        env_path.write_bytes(original.encode("utf-8"))
        for host in HOSTS:
            with self.subTest(host=Path(host).name):
                result = self.run_init(host, SYNTHETIC_KEY, "-ProductHome", str(product))
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertNotIn(SYNTHETIC_KEY, result.stdout + result.stderr)
                raw = env_path.read_bytes()
                self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
                text = raw.decode("utf-8")
                self.assertIn("# 注释 comment", text)
                self.assertIn("OTHER=keep-me", text)
                self.assertIn("STEP5_MODEL_ID=step-5", text)
                self.assertEqual(text.count("STEP_PLAN_API_KEY"), 1)
                self.assertIn(f"STEP_PLAN_API_KEY={SYNTHETIC_KEY}", text)
                self.assertNotIn("old-key", text)
                self.assertNotIn("duplicate-old", text)
                self.assertNotIn("\n", text.replace("\r\n", ""))
                values = parse_env_file(env_path)
                self.assertEqual(values["STEP_PLAN_API_KEY"], SYNTHETIC_KEY)
                self.assertEqual(values["OTHER"], "keep-me")
                self.assertEqual(values["STEP5_MODEL_ID"], "step-5")
        leftovers = [p.name for p in product.iterdir() if p.name.endswith(".tmp")]
        self.assertEqual(leftovers, [])

    def test_path_precedence_explicit_env_and_default(self):
        explicit = self.root / "explicit-home"
        env_home = self.root / "env-home"
        default_local = self.root / "localappdata"
        host = HOSTS[0]
        result = self.run_init(
            host, SYNTHETIC_KEY, "-ProductHome", str(explicit), env_extra={"STEP_ROUTER_HOME": str(env_home)},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((explicit / ".env").exists())
        self.assertFalse(env_home.exists())
        self.assertEqual(parse_env_file(explicit / ".env")["STEP_PLAN_API_KEY"], SYNTHETIC_KEY)

        result = self.run_init(host, SYNTHETIC_KEY, env_extra={"STEP_ROUTER_HOME": str(env_home)})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((env_home / ".env").exists())
        self.assertEqual(parse_env_file(env_home / ".env")["STEP_PLAN_API_KEY"], SYNTHETIC_KEY)

        result = self.run_init(
            host, SYNTHETIC_KEY, env_extra={"STEP_ROUTER_HOME": "", "LOCALAPPDATA": str(default_local)},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(parse_env_file(default_local / "StepRouter" / ".env")["STEP_PLAN_API_KEY"], SYNTHETIC_KEY)
        self.assertNotIn(SYNTHETIC_KEY, result.stdout + result.stderr)

    def test_new_file_is_created_with_header_and_no_trailing_garbage(self):
        product = self.root / "fresh"
        result = self.run_init(HOSTS[0], SYNTHETIC_KEY, "-ProductHome", str(product))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        text = (product / ".env").read_text(encoding="utf-8")
        self.assertIn("STEP_PLAN_API_KEY=" + SYNTHETIC_KEY, text)
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(parse_env_file(product / ".env")["STEP_PLAN_API_KEY"], SYNTHETIC_KEY)

    def test_invalid_keys_are_rejected_and_existing_file_is_unchanged(self):
        product = self.root / "invalid"
        product.mkdir()
        env_path = product / ".env"
        original = "# keep\r\nSTEP_PLAN_API_KEY=existing\r\nOTHER=1\r\n"
        env_path.write_bytes(original.encode("utf-8"))
        for key in ("", "   ", "bad key with spaces", 'quoted"key', "line\nbreak"):
            with self.subTest(key=repr(key)):
                result = self.run_init(HOSTS[0], key, "-ProductHome", str(product))
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(env_path.read_bytes(), original.encode("utf-8"))
                if key.strip():
                    self.assertNotIn(key, result.stdout + result.stderr)
        leftovers = [p.name for p in product.iterdir() if p.name.endswith(".tmp")]
        self.assertEqual(leftovers, [])


FAKE_LAUNCHER = '''\
import json
import os
import sys
from pathlib import Path


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    log = os.environ.get("SR_FAKE_LOG")
    if log:
        Path(log).write_text(json.dumps({"argv": args, "cwd": os.getcwd()}), encoding="utf-8")
    print("FAKE_SR_OK")
    return int(os.environ.get("SR_FAKE_EXIT", "0"))
'''


def make_fake_repo(directory: Path) -> Path:
    repo = directory / "仓库 目录 with space"
    (repo / "scripts").mkdir(parents=True)
    (repo / "step_router").mkdir()
    for name in ("sr.py", "sr.ps1", "sr.cmd", "install_sr.ps1"):
        shutil.copy2(REPO / "scripts" / name, repo / "scripts" / name)
    (repo / "step_router" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "step_router" / "launcher.py").write_text(FAKE_LAUNCHER, encoding="utf-8")
    return repo


@unittest.skipUnless(os.name == "nt" and HOSTS, "Windows PowerShell hosts are required")
class InstallerAndWrapperTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo = make_fake_repo(self.root)
        self.target = self.root / "bin 目录 with space"
        self.project = self.root / "项目 with space"
        self.project.mkdir()

    def install(self, host: str, *extra: str, env: dict[str, str] | None = None):
        script = self.repo / "scripts" / "install_sr.ps1"
        return run_host(host, ["-File", str(script), "-TargetDir", str(self.target), *extra], env=env)

    def test_repo_cmd_is_ascii_and_crlf(self):
        data = (REPO / "scripts" / "sr.cmd").read_bytes()
        data.decode("ascii")
        text = data.decode("ascii")
        self.assertIn("\r\n", text)
        self.assertNotIn("\n", text.replace("\r\n", ""))

    def test_install_and_run_wrappers_from_chinese_space_paths(self):
        for host in HOSTS:
            with self.subTest(host=Path(host).name):
                result = self.install(host)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                cmd_wrapper = self.target / "sr.cmd"
                ps_wrapper = self.target / "sr.ps1"
                self.assertTrue(cmd_wrapper.exists())
                self.assertTrue(ps_wrapper.exists())
                cmd_bytes = cmd_wrapper.read_bytes()
                cmd_bytes.decode("ascii")
                self.assertIn(b"\r\n", cmd_bytes)
                self.assertTrue(ps_wrapper.read_bytes().startswith(b"\xef\xbb\xbf"))
                self.assertIn("uninstall", result.stdout.lower())

                log = self.root / f"log-{Path(host).stem}.json"
                env = clean_env(SR_FAKE_LOG=str(log), SR_FAKE_EXIT="7")
                args = ["a b", "--flag", "中文"]
                cmd_result = subprocess.run(
                    [str(cmd_wrapper), *args],
                    cwd=str(self.project), env=env, capture_output=True, text=True,
                    encoding="utf-8", errors="replace", timeout=120,
                )
                self.assertEqual(cmd_result.returncode, 7, cmd_result.stdout + cmd_result.stderr)
                self.assertIn("FAKE_SR_OK", cmd_result.stdout)
                payload = json.loads(log.read_text(encoding="utf-8"))
                self.assertEqual(payload["argv"], args)
                self.assertEqual(Path(payload["cwd"]).resolve(), self.project.resolve())

                log.unlink()
                ps_result = run_host(host, ["-File", str(ps_wrapper), *args], env=env, cwd=self.project)
                self.assertEqual(ps_result.returncode, 7, ps_result.stdout + ps_result.stderr)
                self.assertIn("FAKE_SR_OK", ps_result.stdout)
                payload = json.loads(log.read_text(encoding="utf-8"))
                self.assertEqual(payload["argv"], args)
                self.assertEqual(Path(payload["cwd"]).resolve(), self.project.resolve())

    def test_step_router_python_override_and_missing_python_fail_clearly(self):
        host = HOSTS[0]
        self.assertEqual(self.install(host).returncode, 0)
        log = self.root / "log-python.json"
        env = clean_env(SR_FAKE_LOG=str(log), STEP_ROUTER_PYTHON=sys_executable())
        result = run_host(host, ["-File", str(self.target / "sr.ps1"), "hello"], env=env, cwd=self.project)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(json.loads(log.read_text(encoding="utf-8"))["argv"], ["hello"])

        env = clean_env(STEP_ROUTER_PYTHON=str(self.root / "missing-python.exe"))
        result = run_host(host, ["-File", str(self.target / "sr.ps1"), "hello"], env=env, cwd=self.project)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("STEP_ROUTER_PYTHON not found", result.stderr)
        result = subprocess.run(
            [str(self.target / "sr.cmd"), "hello"],
            cwd=str(self.project), env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=120,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("STEP_ROUTER_PYTHON not found", result.stderr)

    def test_installer_refuses_conflicting_sr_command(self):
        other = self.root / "otherbin"
        other.mkdir()
        (other / "sr.cmd").write_text("@echo off\r\necho other\r\n", encoding="ascii")
        env = clean_env(PATH=str(other) + os.pathsep + os.environ.get("PATH", ""))
        result = self.install(HOSTS[0], env=env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('existing "sr" command', result.stderr)
        self.assertFalse((self.target / "sr.cmd").exists())
        self.assertFalse((self.target / "sr.ps1").exists())

    def test_installer_refuses_unowned_files_and_uninstall_removes_only_owned(self):
        self.target.mkdir(parents=True)
        (self.target / "sr.ps1").write_text("# not ours\n", encoding="utf-8")
        result = self.install(HOSTS[0])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("refusing to overwrite", result.stderr)
        self.assertFalse((self.target / "sr.cmd").exists())

        (self.target / "sr.ps1").unlink()
        self.assertEqual(self.install(HOSTS[0]).returncode, 0)
        unrelated = self.target / "other.txt"
        unrelated.write_text("keep\n", encoding="utf-8")
        result = self.install(HOSTS[0], "-Uninstall")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse((self.target / "sr.cmd").exists())
        self.assertFalse((self.target / "sr.ps1").exists())
        self.assertTrue(unrelated.exists())

        # Unowned sr.ps1 blocks uninstall before anything is deleted.
        self.assertEqual(self.install(HOSTS[0]).returncode, 0)
        (self.target / "sr.ps1").write_text("# not ours\n", encoding="utf-8")
        result = self.install(HOSTS[0], "-Uninstall")
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue((self.target / "sr.cmd").exists())
        self.assertTrue((self.target / "sr.ps1").exists())

    def test_installer_refuses_shadowing_binary_in_target_dir(self):
        self.target.mkdir(parents=True)
        (self.target / "sr.exe").write_bytes(b"not-a-real-exe")
        result = self.install(HOSTS[0])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("sr.exe", result.stderr)


def sys_executable() -> str:
    import sys

    return sys.executable


if __name__ == "__main__":
    unittest.main()
