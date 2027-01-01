from __future__ import annotations

import contextlib
import io
import json
import os
import shlex
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from step_router import launcher, service, step_code
from step_router.step_code import (
    AUTO_MODEL,
    FLASH_MODEL,
    PLACEHOLDER_API_KEY,
    PROVIDER_ID,
    STEP5_MODEL,
    ConfigError,
    build_cli_args,
    build_cli_env,
    build_provider_config,
    config_status,
    ensure_config,
    model_entries,
    product_paths,
    resolve_product_root,
)

SECRET = "sk-synthetic-secret-value-0123456789"


def paths_for(root: Path) -> step_code.ProductPaths:
    return product_paths(root)


class IsolatedConfigTests(unittest.TestCase):
    def test_first_run_creates_isolated_config_with_three_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = paths_for(Path(tmp) / "home")
            written = ensure_config(paths, "http://127.0.0.1:8899/v1")
            self.assertTrue(written)
            self.assertTrue(paths.agent_dir.is_dir())
            document = json.loads(paths.config_path.read_text(encoding="utf-8"))
            provider = document["providers"][PROVIDER_ID]
            self.assertEqual(provider["api"], "anthropic-messages")
            self.assertEqual(provider["baseUrl"], "http://127.0.0.1:8899/v1")
            self.assertEqual(provider["apiKey"], PLACEHOLDER_API_KEY)
            models = {model["id"]: model for model in provider["models"]}
            self.assertEqual(set(models), {AUTO_MODEL, STEP5_MODEL, FLASH_MODEL})
            for model in models.values():
                self.assertEqual(model["model"], model["id"])
                self.assertEqual(model["input"], ["text"])
                self.assertTrue(model["reasoning"])
                self.assertGreater(model["maxTokens"], 2048)
                compat = model["compat"]
                self.assertIs(compat["supportsEagerToolInputStreaming"], False)
                self.assertIs(compat["supportsLongCacheRetention"], True)
                self.assertIs(compat["sendSessionAffinityHeaders"], True)
                self.assertIs(compat["supportsCacheControlOnTools"], True)
                self.assertIs(compat["supportsTemperature"], False)
            self.assertEqual(models[STEP5_MODEL]["compat"]["forceAdaptiveThinking"], True)
            self.assertEqual(models[AUTO_MODEL]["compat"]["forceAdaptiveThinking"], True)
            self.assertNotIn("forceAdaptiveThinking", models[FLASH_MODEL]["compat"])
            self.assertEqual(models[STEP5_MODEL]["thinkingLevelMap"], {"xhigh": "xhigh", "max": "max"})
            self.assertNotIn("thinkingLevelMap", models[AUTO_MODEL])
            self.assertNotIn("thinkingLevelMap", models[FLASH_MODEL])
            self.assertNotIn(SECRET, paths.config_path.read_text(encoding="utf-8"))

    def test_auto_uses_adaptive_thinking_without_step5_extended_effort(self):
        entries = {entry["id"]: entry for entry in model_entries()}
        auto = entries[AUTO_MODEL]
        step5 = entries[STEP5_MODEL]
        flash = entries[FLASH_MODEL]
        self.assertIs(auto["compat"]["forceAdaptiveThinking"], True)
        self.assertIs(step5["compat"]["forceAdaptiveThinking"], True)
        self.assertNotIn("forceAdaptiveThinking", flash["compat"])
        self.assertNotIn("thinkingLevelMap", auto)
        self.assertNotIn("thinkingLevelMap", flash)
        self.assertEqual(step5["thinkingLevelMap"], {"xhigh": "xhigh", "max": "max"})
        for model in (auto, flash):
            self.assertIs(model["reasoning"], True)
            self.assertIs(model["compat"]["supportsTemperature"], False)
            self.assertIs(model["compat"]["supportsCacheControlOnTools"], True)

    def test_second_run_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = paths_for(Path(tmp) / "home")
            self.assertTrue(ensure_config(paths, "http://127.0.0.1:8899/v1"))
            before = paths.config_path.read_bytes()
            mtime = paths.config_path.stat().st_mtime_ns
            self.assertFalse(ensure_config(paths, "http://127.0.0.1:8899/v1"))
            self.assertEqual(paths.config_path.read_bytes(), before)
            self.assertEqual(paths.config_path.stat().st_mtime_ns, mtime)
            self.assertEqual(config_status(paths, "http://127.0.0.1:8899/v1").kind, "ok")

    def test_preserves_user_managed_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = paths_for(Path(tmp) / "home")
            paths.step_code_root.mkdir(parents=True)
            document = {
                "providers": {PROVIDER_ID: build_provider_config("http://127.0.0.1:8899/v1")},
                "activeModel": "step-5-explicit",
                "defaultProvider": PROVIDER_ID,
                "defaultModel": "step-router",
                "tools": {"approval": {"preset": "auto", "mode": "auto"}},
                "feedback": {"enabled": False},
                "userNote": "keep me",
            }
            paths.config_path.write_text(json.dumps(document, indent=2), encoding="utf-8")
            self.assertFalse(ensure_config(paths, "http://127.0.0.1:8899/v1"))
            updated = json.loads(paths.config_path.read_text(encoding="utf-8"))
            self.assertEqual(updated["activeModel"], "step-5-explicit")
            self.assertEqual(updated["tools"], {"approval": {"preset": "auto", "mode": "auto"}})
            self.assertEqual(updated["feedback"], {"enabled": False})
            self.assertEqual(updated["userNote"], "keep me")
            self.assertEqual(updated["providers"][PROVIDER_ID]["baseUrl"], "http://127.0.0.1:8899/v1")

    def test_existing_auto_provider_upgrades_adaptive_thinking_preserving_user_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = paths_for(Path(tmp) / "home")
            paths.step_code_root.mkdir(parents=True)
            endpoint = "http://127.0.0.1:8899/v1"
            base_compat = {
                "supportsEagerToolInputStreaming": False,
                "supportsLongCacheRetention": True,
                "sendSessionAffinityHeaders": True,
                "supportsCacheControlOnTools": True,
                "supportsTemperature": False,
            }

            def legacy_entry(model_id: str, name: str, *, adaptive: bool = False, extended: bool = False) -> dict:
                compat = dict(base_compat)
                if adaptive:
                    compat["forceAdaptiveThinking"] = True
                entry = {
                    "id": model_id,
                    "model": model_id,
                    "name": name,
                    "reasoning": True,
                    "input": ["text"],
                    "contextWindow": 128000,
                    "maxTokens": 16384,
                    "compat": compat,
                }
                if extended:
                    entry["thinkingLevelMap"] = {"xhigh": "xhigh", "max": "max"}
                return entry

            legacy_document = {
                "providers": {
                    PROVIDER_ID: {
                        "name": "Step Router Local",
                        "api": "anthropic-messages",
                        "baseUrl": endpoint,
                        "apiKey": PLACEHOLDER_API_KEY,
                        "models": [
                            legacy_entry(AUTO_MODEL, "Step Router Auto"),
                            legacy_entry(STEP5_MODEL, "Step 5 (Routed)", adaptive=True, extended=True),
                            legacy_entry(FLASH_MODEL, "Step 3.7 Flash (Routed)"),
                        ],
                    }
                },
                "activeModel": STEP5_MODEL,
                "defaultProvider": PROVIDER_ID,
                "defaultModel": AUTO_MODEL,
                "theme": "dark",
                "tools": {"approval": {"preset": "auto", "mode": "auto"}},
                "feedback": {"enabled": False},
                "customNonManaged": {"keep": ["this", 1, True]},
            }
            paths.config_path.write_text(json.dumps(legacy_document, indent=2), encoding="utf-8")

            self.assertEqual(config_status(paths, endpoint).kind, "outdated")
            self.assertTrue(ensure_config(paths, endpoint))
            upgraded = json.loads(paths.config_path.read_text(encoding="utf-8"))
            self.assertEqual(list(upgraded["providers"]), [PROVIDER_ID])
            provider = upgraded["providers"][PROVIDER_ID]
            models = {model["id"]: model for model in provider["models"]}
            self.assertEqual(set(models), {AUTO_MODEL, STEP5_MODEL, FLASH_MODEL})
            self.assertIs(models[AUTO_MODEL]["compat"]["forceAdaptiveThinking"], True)
            self.assertNotIn("thinkingLevelMap", models[AUTO_MODEL])
            self.assertIs(models[STEP5_MODEL]["compat"]["forceAdaptiveThinking"], True)
            self.assertEqual(models[STEP5_MODEL]["thinkingLevelMap"], {"xhigh": "xhigh", "max": "max"})
            self.assertNotIn("forceAdaptiveThinking", models[FLASH_MODEL]["compat"])
            self.assertNotIn("thinkingLevelMap", models[FLASH_MODEL])
            self.assertEqual(provider["baseUrl"], endpoint)
            self.assertEqual(provider["apiKey"], PLACEHOLDER_API_KEY)
            for key in (
                "activeModel", "defaultProvider", "defaultModel", "theme",
                "tools", "feedback", "customNonManaged",
            ):
                self.assertEqual(upgraded[key], legacy_document[key], key)
            self.assertNotIn(SECRET, paths.config_path.read_text(encoding="utf-8"))
            self.assertEqual(config_status(paths, endpoint).kind, "ok")

            before = paths.config_path.read_bytes()
            mtime = paths.config_path.stat().st_mtime_ns
            self.assertFalse(ensure_config(paths, endpoint))
            self.assertEqual(paths.config_path.read_bytes(), before)
            self.assertEqual(paths.config_path.stat().st_mtime_ns, mtime)

    def test_endpoint_change_updates_only_managed_provider(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = paths_for(Path(tmp) / "home")
            ensure_config(paths, "http://127.0.0.1:8899/v1")
            document = json.loads(paths.config_path.read_text(encoding="utf-8"))
            document["theme"] = "dark"
            paths.config_path.write_text(json.dumps(document), encoding="utf-8")
            self.assertEqual(config_status(paths, "http://127.0.0.1:19001/v1").kind, "outdated")
            self.assertTrue(ensure_config(paths, "http://127.0.0.1:19001/v1"))
            updated = json.loads(paths.config_path.read_text(encoding="utf-8"))
            self.assertEqual(updated["providers"][PROVIDER_ID]["baseUrl"], "http://127.0.0.1:19001/v1")
            self.assertEqual(updated["theme"], "dark")

    def test_corrupt_config_is_not_silently_overwritten(self):
        for content in ("{not json", "[]", "42", '"text"'):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as tmp:
                paths = paths_for(Path(tmp) / "home")
                paths.step_code_root.mkdir(parents=True)
                paths.config_path.write_text(content, encoding="utf-8")
                with self.assertRaises(ConfigError) as raised:
                    ensure_config(paths, "http://127.0.0.1:8899/v1")
                self.assertIn("Fix the file or delete it", str(raised.exception))
                self.assertEqual(paths.config_path.read_text(encoding="utf-8"), content)
                self.assertEqual(config_status(paths, "http://127.0.0.1:8899/v1").kind, "invalid")

    def test_conflicting_provider_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = paths_for(Path(tmp) / "home")
            paths.step_code_root.mkdir(parents=True)
            document = {"providers": {"external-provider": {"api": "anthropic-messages"}}}
            paths.config_path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(ConfigError) as raised:
                ensure_config(paths, "http://127.0.0.1:8899/v1")
            self.assertIn("unexpected providers", str(raised.exception))
            self.assertIn("external-provider", str(raised.exception))
            self.assertEqual(json.loads(paths.config_path.read_text(encoding="utf-8")), document)
            self.assertEqual(config_status(paths, "http://127.0.0.1:8899/v1").kind, "conflict")

    def test_provider_section_with_wrong_type_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = paths_for(Path(tmp) / "home")
            paths.step_code_root.mkdir(parents=True)
            paths.config_path.write_text('{"providers": []}', encoding="utf-8")
            with self.assertRaises(ConfigError):
                ensure_config(paths, "http://127.0.0.1:8899/v1")

    def test_concurrent_first_run_processes_produce_valid_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "home"
            script = (
                "import sys\n"
                "from pathlib import Path\n"
                "from step_router import step_code\n"
                "paths = step_code.product_paths(Path(sys.argv[1]))\n"
                "step_code.ensure_config(paths, 'http://127.0.0.1:8899/v1')\n"
            )
            env = {key: value for key, value in os.environ.items() if not key.startswith(("STEP_", "STEPCODE_"))}
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
            processes = [
                subprocess.Popen([sys.executable, "-c", script, str(root)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                for _ in range(3)
            ]
            for process in processes:
                out, err = process.communicate(timeout=60)
                self.assertEqual(process.returncode, 0, (out, err))
            paths = paths_for(root)
            document = json.loads(paths.config_path.read_text(encoding="utf-8"))
            self.assertEqual(list(document["providers"]), [PROVIDER_ID])
            self.assertEqual(len(document["providers"][PROVIDER_ID]["models"]), 3)
            self.assertEqual(config_status(paths, "http://127.0.0.1:8899/v1").kind, "ok")

    def test_concurrent_threads_do_not_corrupt_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = paths_for(Path(tmp) / "home")
            errors: list[BaseException] = []
            barrier = threading.Barrier(4)

            def worker():
                try:
                    barrier.wait(timeout=10)
                    ensure_config(paths, "http://127.0.0.1:8899/v1")
                except BaseException as exc:  # pragma: no cover - asserted below
                    errors.append(exc)

            threads = [threading.Thread(target=worker) for _ in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)
            self.assertEqual(errors, [])
            document = json.loads(paths.config_path.read_text(encoding="utf-8"))
            self.assertEqual(list(document["providers"]), [PROVIDER_ID])

    def test_original_step_code_directory_is_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "user"
            original = home / ".stepcode"
            (original / "agent" / "sessions").mkdir(parents=True)
            files = {
                original / "models.json": '{"providers": {"step": {}}}',
                original / "config.toml": "# user config\n",
                original / "auth.json": '{"step": {"type": "api_key"}}',
                original / "agent" / "sessions" / "s.jsonl": "{}\n",
            }
            for path, content in files.items():
                path.write_text(content, encoding="utf-8")
            before = {path: path.read_bytes() for path in files}
            base_env = {"USERPROFILE": str(home), "HOME": str(home), "PATH": os.environ.get("PATH", "")}
            root = Path(tmp) / "router-home"
            paths = paths_for(root)
            ensure_config(paths, "http://127.0.0.1:8899/v1")
            env = build_cli_env(base_env, paths)
            self.assertEqual({path: path.read_bytes() for path in files}, before)
            for value in env.values():
                self.assertNotIn(str(original), value)
            self.assertEqual(Path(env["STEP_CODING_AGENT_DIR"]), paths.agent_dir.resolve())
            self.assertEqual(Path(env["STEPCODE_CONFIG_PATH"]), paths.config_path.resolve())

    def test_product_root_override_and_defaults(self):
        self.assertEqual(
            resolve_product_root({"STEP_ROUTER_HOME": "/tmp/sr-custom"}),
            Path("/tmp/sr-custom").resolve(),
        )
        if os.name == "nt":
            local = Path("C:/Users/Example/AppData/Local")
            roaming = Path("C:/Users/Example/AppData/Roaming")
            self.assertEqual(
                step_code.default_product_root({"LOCALAPPDATA": str(local), "APPDATA": str(roaming)}),
                local / "StepRouter",
            )
            self.assertEqual(step_code.default_product_root({"APPDATA": str(roaming)}), roaming / "StepRouter")
            self.assertEqual(step_code.default_product_root({}), Path.home() / "AppData" / "Local" / "StepRouter")
        else:
            self.assertEqual(
                step_code.default_product_root({"XDG_DATA_HOME": "/tmp/data"}), Path("/tmp/data/step-router"),
            )
            self.assertEqual(step_code.default_product_root({}), Path.home() / ".local" / "share" / "step-router")


class CliEnvironmentTests(unittest.TestCase):
    def test_inherited_environment_cannot_redirect_the_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = paths_for(Path(tmp) / "home")
            base_env = {
                "PATH": "/usr/bin",
                "HOME": "/home/example",
                "NO_PROXY": "internal.example",
                "no_proxy": "internal.example",
                "HTTPS_PROXY": "http://proxy.example:8080",
                "AI_AGENT": "other",
                "STEP_BASE_URL": "https://api.stepfun.com/v1",
                "STEP_PROVIDER": "step",
                "STEP_MODEL": "step-5-preview",
                "STEP_MODEL_PROVIDER": "step",
                "STEP_API_KEY": SECRET,
                "STEP_PLAN_API_KEY": SECRET,
                "STEP_PLAN_BASE_URL": "https://api.stepfun.com/step_plan/v1",
                "STEP_APPROVAL_MODE": "auto",
                "STEP_NON_INTERACTIVE_APPROVAL": "allow",
                "STEP_AUTOPILOT": "1",
                "STEP_LOGIN_PROFILE_API_URL": "https://example.invalid",
                "STEPCODE_CONFIG_PATH": "/tmp/other-config.json",
                "STEPCODE_CONFIG_DIR": ".other",
                "STEPCODE_AUTH_PATH": "/home/example/.stepcode/auth.json",
                "STEPCODE_LEGACY_AUTH_PATH": "/home/example/.stepcode/legacy-auth.json",
                "STEPCODE_STORAGE_ROOT_DIR": "/home/example/.stepcode",
                "STEPCODE_DEFAULT_PROVIDER": "step",
                "STEPCODE_DEFAULT_MODEL": "step-5-preview",
                "STEPCODE_DEFAULT_THEME": "other-theme",
                "STEPCODE_APP_NAME": "other",
                "STEPCODE_ENTRYPOINT": "1",
                "STEPCODE_VERSION_OVERRIDE": "9.9.9",
                "STEPCODE_BUILD_VERSION": "1.1.3",
                "STEP_CLIENT": "other-client",
                "STEP_CODING_AGENT_DIR": "/home/example/.stepcode/agent",
                "STEP_CODING_AGENT_SESSION_DIR": "/home/example/.stepcode/agent/sessions",
                "STEP_MAX_CONTEXT_TOKENS": "4096",
                "STEP_MAX_OUTPUT_TOKENS": "512",
                "STEP_ROUTER_BASE_URL": "http://127.0.0.1:9999/v1",
                "STEPTHESIS_ROUTER_BASE_URL": "http://127.0.0.1:9998/v1",
                "STEP_ROUTER_API_KEY": "local-router-key",
                "STEP_ROUTER_CODE_ENDPOINT": "http://127.0.0.1:9997/v1",
                "STEPFUN_MESSAGES_ENDPOINT": "https://example.invalid",
                "STEPCODE_DISABLE_TELEMETRY": "0",
                "STEPCODE_DISABLE_UPDATE_CHECK": "0",
                "STEPCODE_DISABLE_PI_SERVICES": "0",
                "STEP_DISABLE_WORKFLOW": "0",
            }
            env = build_cli_env(base_env, paths)
            self.assertEqual(env["STEP_CODING_AGENT_DIR"], str(paths.agent_dir.resolve()))
            self.assertEqual(env["STEPCODE_CONFIG_PATH"], str(paths.config_path.resolve()))
            self.assertEqual(env["STEPCODE_AUTH_PATH"], str(paths.step_code_root.resolve() / "auth.json"))
            self.assertEqual(env["STEPCODE_LEGACY_AUTH_PATH"], str(paths.step_code_root.resolve() / "legacy-auth.json"))
            self.assertEqual(env["STEPCODE_STORAGE_ROOT_DIR"], str(paths.step_code_root.resolve()))
            self.assertEqual(env["STEPCODE_ENTRYPOINT"], "1")
            self.assertEqual(env["STEP_PROVIDER"], PROVIDER_ID)
            self.assertEqual(env["STEP_MODEL"], AUTO_MODEL)
            self.assertEqual(env["STEPCODE_DISABLE_TELEMETRY"], "1")
            self.assertEqual(env["STEPCODE_DISABLE_UPDATE_CHECK"], "1")
            self.assertEqual(env["STEPCODE_DISABLE_TUI_UPDATE_CHECK"], "1")
            self.assertEqual(env["STEPCODE_DISABLE_PI_SERVICES"], "1")
            self.assertEqual(env["STEP_DISABLE_WORKFLOW"], "1")
            for removed in (
                "AI_AGENT", "STEP_BASE_URL", "STEP_API_KEY", "STEP_PLAN_API_KEY", "STEP_PLAN_BASE_URL",
                "STEP_MODEL_PROVIDER", "STEP_APPROVAL_MODE", "STEP_NON_INTERACTIVE_APPROVAL",
                "STEP_AUTOPILOT", "STEP_LOGIN_PROFILE_API_URL", "STEPFUN_MESSAGES_ENDPOINT",
                "STEPCODE_CONFIG_DIR", "STEPCODE_VERSION_OVERRIDE", "STEPCODE_BUILD_VERSION",
                "STEPCODE_DEFAULT_PROVIDER", "STEPCODE_DEFAULT_MODEL", "STEPCODE_DEFAULT_THEME",
                "STEPCODE_APP_NAME", "STEP_CLIENT",
                "STEP_CODING_AGENT_SESSION_DIR", "STEP_MAX_CONTEXT_TOKENS", "STEP_MAX_OUTPUT_TOKENS",
                "STEP_ROUTER_BASE_URL", "STEPTHESIS_ROUTER_BASE_URL", "STEP_ROUTER_API_KEY",
                "STEP_ROUTER_CODE_ENDPOINT",
            ):
                self.assertNotIn(removed, env, removed)
            for name, value in env.items():
                if name in ("HOME",):
                    continue
                self.assertNotIn("/home/example", value, name)
            self.assertNotIn("/tmp/other-config.json", json.dumps(env))
            self.assertEqual(env["PATH"], "/usr/bin")
            self.assertEqual(env["HTTPS_PROXY"], "http://proxy.example:8080")
            no_proxy = env["NO_PROXY"].split(",")
            for host in ("internal.example", "127.0.0.1", "localhost", "::1"):
                self.assertIn(host, no_proxy)
            self.assertEqual(env["no_proxy"], env["NO_PROXY"])
            self.assertNotIn(SECRET, json.dumps(env))

    def test_controlled_env_isolates_child_home_and_flags_without_mutating_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = paths_for(Path(tmp) / "home")
            original_home = str(Path(tmp) / "user-home")
            base_env = {
                "HOME": original_home,
                "USERPROFILE": original_home,
                "XDG_CONFIG_HOME": str(Path(tmp) / "user-config"),
                "XDG_DATA_HOME": str(Path(tmp) / "user-data"),
                "XDG_CACHE_HOME": str(Path(tmp) / "user-cache"),
                "APPDATA": str(Path(tmp) / "user-appdata"),
                "LOCALAPPDATA": str(Path(tmp) / "user-localappdata"),
                "PATH": os.environ.get("PATH", ""),
                "STEP_PLAN_API_KEY": SECRET,
                "STEP_ROUTER_CONTROLLED_ENV": "1",
            }
            before = dict(base_env)

            normal_env = build_cli_env(base_env, paths)
            self.assertEqual(normal_env["HOME"], original_home)
            self.assertEqual(normal_env["USERPROFILE"], original_home)
            self.assertEqual(
                build_cli_args(passthrough=("--extension", "guard.js")),
                ["--extension", "guard.js"],
            )

            controlled_env = build_cli_env(base_env, paths, controlled_env=True)
            controlled_home = (paths.step_code_root / "controlled-home").resolve()
            self.assertEqual(Path(controlled_env["HOME"]), controlled_home)
            self.assertEqual(Path(controlled_env["USERPROFILE"]), controlled_home)
            for name, suffix in (
                ("XDG_CONFIG_HOME", ".config"),
                ("XDG_DATA_HOME", ".local/share"),
                ("XDG_CACHE_HOME", ".cache"),
                ("APPDATA", "AppData/Roaming"),
                ("LOCALAPPDATA", "AppData/Local"),
            ):
                self.assertEqual(Path(controlled_env[name]), controlled_home / suffix)
                self.assertTrue(Path(controlled_env[name]).is_dir())
            self.assertEqual(Path(controlled_env["STEPCODE_CONFIG_PATH"]), paths.config_path.resolve())
            self.assertEqual(Path(controlled_env["STEPCODE_STORAGE_ROOT_DIR"]), paths.step_code_root.resolve())
            self.assertNotIn(SECRET, json.dumps(controlled_env))
            self.assertEqual(base_env, before)

            controlled_args = build_cli_args(
                model=AUTO_MODEL,
                session="session-one",
                passthrough=("--extension", "guard.js", "--print", "hi"),
                controlled_env=True,
            )
            self.assertEqual(
                controlled_args,
                [
                    "--model", AUTO_MODEL, "--session", "session-one",
                    "--no-skills", "--no-extensions", "--no-prompt-templates", "--no-context-files",
                    "--extension", "guard.js", "--print", "hi",
                ],
            )

    def test_controlled_env_requires_cli_flag_support(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = paths_for(Path(tmp) / "home")
            ensure_config(paths, "http://127.0.0.1:8899/v1")
            with patch.object(
                step_code.subprocess, "run",
                return_value=subprocess.CompletedProcess(
                    args=[], returncode=0, stdout="--no-skills --no-extensions", stderr="",
                ),
            ):
                ok, missing = step_code.verify_controlled_cli_support("step", {})
            self.assertFalse(ok)
            self.assertEqual(missing, ["--no-prompt-templates", "--no-context-files"])

            with patch.object(
                step_code.subprocess, "run",
                return_value=subprocess.CompletedProcess(
                    args=[], returncode=0,
                    stdout="--no-skills --no-extensions --no-prompt-templates --no-context-files",
                    stderr="",
                ),
            ):
                ok, missing = step_code.verify_controlled_cli_support("step", {})
            self.assertTrue(ok)
            self.assertEqual(missing, [])

    def test_launcher_refuses_controlled_mode_when_cli_lacks_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            base_env = {
                "STEP_ROUTER_CONTROLLED_ENV": "1",
                "STEP_ROUTER_HOME": str(Path(tmp) / "home"),
                "PATH": os.environ.get("PATH", ""),
            }
            with patch.object(step_code, "find_step_cli", return_value="step"), \
                    patch.object(step_code, "verify_controlled_cli_support", return_value=(False, ["--no-skills"])), \
                    patch.object(step_code, "run_step_cli") as run_cli:
                with contextlib.redirect_stderr(io.StringIO()) as stderr:
                    code = launcher.run_launch(launcher.parse_args(["--print", "hi"]), base_env)
            self.assertEqual(code, launcher.EXIT_ERROR)
            self.assertIn("refusing to launch without isolation", stderr.getvalue())
            run_cli.assert_not_called()

    def test_legacy_step_code_auth_is_never_migrated(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "user"
            legacy = home / ".stepcode" / "auth.json"
            legacy.parent.mkdir(parents=True)
            legacy.write_text(json.dumps({"step": {"type": "oauth", "access": "synthetic-token"}}), encoding="utf-8")
            paths = paths_for(Path(tmp) / "router-home")
            env = build_cli_env({"HOME": str(home), "USERPROFILE": str(home), "PATH": ""}, paths)
            self.assertEqual(
                Path(env["STEPCODE_AUTH_PATH"]), (paths.step_code_root / "auth.json").resolve(),
            )
            self.assertEqual(
                Path(env["STEPCODE_LEGACY_AUTH_PATH"]), (paths.step_code_root / "legacy-auth.json").resolve(),
            )
            self.assertFalse(Path(env["STEPCODE_LEGACY_AUTH_PATH"]).exists())
            self.assertEqual(Path(env["STEPCODE_STORAGE_ROOT_DIR"]), paths.step_code_root.resolve())
            self.assertNotEqual(Path(env["STEPCODE_LEGACY_AUTH_PATH"]), legacy)
            self.assertNotEqual(Path(env["STEPCODE_STORAGE_ROOT_DIR"]), legacy.parent)
            self.assertNotIn(str(legacy.parent), json.dumps(env))

    def test_synthetic_key_never_appears_in_cli_env_or_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = paths_for(Path(tmp) / "home")
            ensure_config(paths, "http://127.0.0.1:8899/v1")
            env = build_cli_env({"STEP_PLAN_API_KEY": SECRET, "PATH": ""}, paths)
            self.assertNotIn(SECRET, json.dumps(env))
            self.assertNotIn(SECRET, paths.config_path.read_text(encoding="utf-8"))

    def test_router_environment_prefers_process_then_product_then_repository(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            repo = temp / "repo"
            product = temp / "product"
            repo.mkdir()
            product.mkdir()
            (repo / ".env").write_text(
                "STEP_PLAN_API_KEY=repo-key\nSTEP_PLAN_BASE_URL=https://api.stepfun.com/step_plan/v1\n"
                "STEP5_MODEL_ID=repo-step5\n",
                encoding="utf-8",
            )
            (product / ".env").write_text(
                "STEP_PLAN_API_KEY=product-key\nSTEP5_MODEL_ID=product-step5\n", encoding="utf-8",
            )
            with patch.object(step_code, "ROOT", repo):
                env = launcher.router_environment({}, product)
                self.assertEqual(env["STEP_PLAN_API_KEY"], "product-key")
                self.assertEqual(env["STEP5_MODEL_ID"], "product-step5")
                self.assertEqual(env["STEP_PLAN_BASE_URL"], "https://api.stepfun.com/step_plan/v1")
                env = launcher.router_environment({"STEP_PLAN_API_KEY": "process-key"}, product)
                self.assertEqual(env["STEP_PLAN_API_KEY"], "process-key")
                (product / ".env").unlink()
                env = launcher.router_environment({}, product)
                self.assertEqual(env["STEP_PLAN_API_KEY"], "repo-key")
                self.assertEqual(env["STEP5_MODEL_ID"], "repo-step5")

    def test_project_dotenv_is_never_read_as_router_credential(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            repo = temp / "repo"
            repo.mkdir()
            project = temp / "project"
            project.mkdir()
            (project / ".env").write_text("STEP_PLAN_API_KEY=project-secret\n", encoding="utf-8")
            with patch.object(step_code, "ROOT", repo):
                env = launcher.router_environment({}, temp / "product")
                self.assertEqual(env["STEP_PLAN_API_KEY"], "")
                self.assertNotIn("project-secret", json.dumps(env))

    def test_disabled_env_files_ignore_product_and_repository_dotenv(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            repo = temp / "repo"
            product = temp / "product"
            repo.mkdir()
            product.mkdir()
            (repo / ".env").write_text("STEP_PLAN_API_KEY=repo-synthetic\n", encoding="utf-8")
            (product / ".env").write_text("STEP_PLAN_API_KEY=product-synthetic\n", encoding="utf-8")
            with patch.object(step_code, "ROOT", repo), \
                    patch.object(launcher, "parse_env_file", side_effect=AssertionError("must not read .env")):
                env = launcher.router_environment({}, product, read_env_files=False)
            self.assertEqual(env["STEP_PLAN_API_KEY"], "")
            self.assertNotIn("synthetic", json.dumps(env))

    def test_model_entries_are_stable_and_do_not_claim_vision(self):
        entries = {entry["id"]: entry for entry in model_entries()}
        self.assertEqual(set(entries), {AUTO_MODEL, STEP5_MODEL, FLASH_MODEL})
        self.assertEqual(entries[AUTO_MODEL]["name"], "Step Router Auto")
        self.assertEqual(entries[STEP5_MODEL]["name"], "Step 5 (Routed)")
        self.assertEqual(entries[FLASH_MODEL]["name"], "Step 3.7 Flash (Routed)")
        for entry in entries.values():
            self.assertEqual(entry["input"], ["text"])


WINDOWS_MIGRATION_CLI = (
    "@echo off\r\n"
    "if not defined STEPCODE_LEGACY_AUTH_PATH (\r\n"
    "  if exist \"%USERPROFILE%\\.stepcode\\auth.json\" echo MIGRATED>\"%~dp0migrated.marker\"\r\n"
    ")\r\n"
    "echo 9.9.9\r\n"
    "exit /b 0\r\n"
)


def write_migration_cli(directory: Path) -> Path:
    """Simulate the native CLI's legacy auth fallback in a real subprocess."""
    if os.name == "nt":
        path = directory / "fake_step.cmd"
        path.write_bytes(WINDOWS_MIGRATION_CLI.encode("ascii"))
    else:
        path = directory / "fake_step"
        path.write_text(
            '#!/bin/sh\n'
            'if [ -z "$STEPCODE_LEGACY_AUTH_PATH" ] && [ -f "$HOME/.stepcode/auth.json" ]; then\n'
            '    echo MIGRATED > "$(dirname "$0")/migrated.marker"\n'
            'fi\n'
            'echo 9.9.9\n',
            encoding="ascii",
        )
        path.chmod(0o700)
    return path


class CliIsolationTests(unittest.TestCase):
    def test_cli_version_uses_unified_isolated_env_and_never_reads_legacy_home_auth(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            home = temp / "fake-home"
            legacy = home / ".stepcode" / "auth.json"
            legacy.parent.mkdir(parents=True)
            legacy.write_text('{"step": {"type": "oauth", "access": "synthetic"}}', encoding="utf-8")
            fake = write_migration_cli(temp)
            marker = temp / "migrated.marker"
            captured: dict = {}
            real_run = subprocess.run

            def capture_run(cmd, **kwargs):
                env = dict(kwargs.get("env") or {})
                captured["env"] = env
                # Compare directories before cleanup: Windows TEMP can use an 8.3 alias.
                root = Path(env["STEPCODE_STORAGE_ROOT_DIR"]).parent.parent.resolve(strict=True)
                legacy_home = home.resolve(strict=True)
                self.assertTrue(Path(kwargs["cwd"]).samefile(root))
                for name in ("STEP_CODING_AGENT_DIR", "STEPCODE_CONFIG_PATH", "STEPCODE_AUTH_PATH",
                             "STEPCODE_LEGACY_AUTH_PATH", "STEPCODE_STORAGE_ROOT_DIR", "STEP_CODING_AGENT_SESSION_DIR"):
                    path = Path(env[name]).resolve()
                    self.assertTrue(path.is_relative_to(root), name)
                    self.assertFalse(path.is_relative_to(legacy_home), name)
                captured["config_existed"] = Path(env["STEPCODE_CONFIG_PATH"]).exists()
                return real_run(cmd, **kwargs)

            base_env = {
                "PATH": os.environ.get("PATH", ""),
                "USERPROFILE": str(home),
                "HOME": str(home),
                "STEP_PLAN_API_KEY": SECRET,
                "STEP_BASE_URL": "https://example.invalid",
                "STEPCODE_LEGACY_AUTH_PATH": str(legacy),
                "STEPCODE_STORAGE_ROOT_DIR": str(home / ".stepcode"),
                "STEPCODE_AUTH_PATH": str(legacy),
            }
            with patch.object(step_code.subprocess, "run", side_effect=capture_run):
                version = step_code.cli_version(str(fake), base_env)
            self.assertEqual(version, "9.9.9")
            self.assertFalse(marker.exists())
            self.assertEqual(
                legacy.read_text(encoding="utf-8"), '{"step": {"type": "oauth", "access": "synthetic"}}',
            )
            env = captured["env"]
            self.assertNotIn("STEP_PLAN_API_KEY", env)
            self.assertNotIn("STEP_BASE_URL", env)
            self.assertNotIn(SECRET, json.dumps(env))
            self.assertEqual(env["STEP_PROVIDER"], PROVIDER_ID)
            self.assertEqual(env["STEP_MODEL"], AUTO_MODEL)
            self.assertEqual(env["STEPCODE_ENTRYPOINT"], "1")
            self.assertEqual(env["STEP_DISABLE_WORKFLOW"], "1")
            self.assertEqual(env["STEPCODE_DISABLE_TELEMETRY"], "1")
            self.assertEqual(env["STEPCODE_DISABLE_UPDATE_CHECK"], "1")
            self.assertNotEqual(Path(env["STEPCODE_LEGACY_AUTH_PATH"]), legacy)
            self.assertNotEqual(Path(env["STEPCODE_STORAGE_ROOT_DIR"]), home / ".stepcode")
            self.assertNotEqual(Path(env["STEPCODE_AUTH_PATH"]), legacy)
            self.assertTrue(captured["config_existed"])
            self.assertFalse(Path(env["STEP_CODING_AGENT_DIR"]).exists())
            self.assertFalse(Path(env["STEPCODE_CONFIG_PATH"]).exists())

    def test_fixture_would_detect_a_missing_legacy_override(self):
        # Sanity check: the fake CLI really does simulate the CLI's fallback.
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            home = temp / "fake-home"
            legacy = home / ".stepcode" / "auth.json"
            legacy.parent.mkdir(parents=True)
            legacy.write_text('{"step": {"type": "oauth", "access": "synthetic"}}', encoding="utf-8")
            fake = write_migration_cli(temp)
            env = {"PATH": os.environ.get("PATH", ""), "USERPROFILE": str(home), "HOME": str(home)}
            result = subprocess.run([str(fake), "--version"], capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), "9.9.9")
            self.assertTrue((temp / "migrated.marker").exists())

    def test_cli_version_cleans_temp_dir_on_failure_nonzero_and_timeout(self):
        for mode in ("nonzero", "timeout", "oserror"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                temp = Path(tmp)
                fake = temp / "fake_step.cmd"
                fake.write_text("@echo off\r\necho 1.2.3\r\nexit /b 3\r\n", encoding="ascii")
                observed: dict = {}

                def fake_run(cmd, **kwargs):
                    observed["agent_dir"] = kwargs["env"]["STEP_CODING_AGENT_DIR"]
                    if mode == "timeout":
                        raise subprocess.TimeoutExpired(cmd, 15)
                    if mode == "oserror":
                        raise OSError("cannot execute")
                    return subprocess.CompletedProcess(cmd, 3, "1.2.3\n", "")

                with patch.object(step_code.subprocess, "run", side_effect=fake_run):
                    self.assertIsNone(step_code.cli_version(str(fake), {"PATH": ""}))
                self.assertFalse(Path(observed["agent_dir"]).exists())

    def test_doctor_uses_isolated_version_probe_without_touching_synthetic_home(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            home = temp / "fake-home"
            legacy = home / ".stepcode" / "auth.json"
            legacy.parent.mkdir(parents=True)
            legacy.write_text('{"step": {"type": "oauth", "access": "synthetic"}}', encoding="utf-8")
            fake = write_migration_cli(temp)
            product = temp / "product"
            env = {
                "PATH": os.environ.get("PATH", ""),
                "USERPROFILE": str(home),
                "HOME": str(home),
                "STEP_ROUTER_HOME": str(product),
                "STEP_ROUTER_STEP_CLI": str(fake),
                "STEP_ROUTER_CODE_ENDPOINT": "http://127.0.0.1:19001/v1",
                "STEP_ROUTER_DISABLE_ENV_FILES": "1",
                "STEP_PLAN_API_KEY": SECRET,
            }
            with patch.object(step_code, "ROOT", temp / "repo"), \
                    patch.object(service, "fetch_models", return_value=(True, set(step_code.REQUIRED_MODELS))), \
                    patch("step_router.router._docker", side_effect=AssertionError("doctor must not run docker")), \
                    contextlib.redirect_stdout(io.StringIO()) as stdout, \
                    contextlib.redirect_stderr(io.StringIO()) as stderr:
                code = launcher.run_doctor(env, False)
            self.assertEqual(code, 0, stdout.getvalue() + stderr.getvalue())
            self.assertIn("[OK] Step Code CLI detected", stdout.getvalue())
            self.assertIn("version 9.9.9", stdout.getvalue())
            self.assertFalse((temp / "migrated.marker").exists())
            self.assertFalse(product.exists())
            self.assertEqual(
                legacy.read_text(encoding="utf-8"), '{"step": {"type": "oauth", "access": "synthetic"}}',
            )
            self.assertNotIn(SECRET, stdout.getvalue() + stderr.getvalue())

    def test_loopback_http_checks_bypass_inherited_proxy(self):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                payload = json.dumps({"data": [{"id": "step-router"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            with patch.dict(os.environ, {
                "HTTP_PROXY": "http://127.0.0.1:1",
                "HTTPS_PROXY": "http://127.0.0.1:1",
                "NO_PROXY": "",
                "no_proxy": "",
            }, clear=False):
                ok, models = service.fetch_models(f"http://127.0.0.1:{server.server_port}/v1")
            self.assertTrue(ok, models)
            self.assertIn("step-router", models)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


def render_posix_help_cli(help_text: str, *, version: str = "0.1.3") -> str:
    return (
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        f"  printf '%s\\n' {shlex.quote(version)} || exit 1\n"
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = "--help" ]; then\n'
        f"  printf '%s' {shlex.quote(help_text)} || exit 1\n"
        "  exit 0\n"
        "fi\n"
        "exit 0\n"
    )


def write_help_cli(directory: Path, help_text: str, *, version: str = "0.1.3") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        path = directory / "step.cmd"
        lines = ["@echo off", 'if "%~1"=="--version" (', f"echo {version}", "exit /b 0", ")"]
        lines += ['if "%~1"=="--help" (']
        for line in help_text.splitlines() or [""]:
            lines.append(f"echo {line}")
        lines += ["exit /b 0", ")", "exit /b 0"]
        path.write_text("\r\n".join(lines) + "\r\n", encoding="ascii", errors="replace")
    else:
        path = directory / "step"
        path.write_text(render_posix_help_cli(help_text, version=version), encoding="utf-8", newline="\n")
        path.chmod(0o700)
    return path


FULL_CONTROLLED_HELP = (
    "Options:\n"
    "  --model PATTERN                Model pattern or ID\n"
    "  --no-skills, -ns               Disable skills discovery and loading\n"
    "  --no-extensions, -ne           Disable extension discovery\n"
    "  --no-prompt-templates, -np     Disable prompt template discovery\n"
    "  --no-context-files, -nc        Disable AGENTS.md and CLAUDE.md discovery\n"
)


class CliPathAndFlagTests(unittest.TestCase):
    def test_p01_relative_override_resolves_to_stable_absolute_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "project"
            fake = write_help_cli(project / "tools", FULL_CONTROLLED_HELP)
            relative = "./" + Path(os.path.relpath(fake, project)).as_posix()
            with contextlib.chdir(project):
                found = step_code.find_step_cli({"PATH": "", "STEP_ROUTER_STEP_CLI": relative})
            self.assertIsNotNone(found)
            self.assertTrue(Path(found).is_absolute())
            self.assertTrue(Path(found).samefile(fake))

    def test_p02_absolute_override_remains_usable(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = write_help_cli(Path(tmp) / "tools", FULL_CONTROLLED_HELP)
            found = step_code.find_step_cli({"PATH": "", "STEP_ROUTER_STEP_CLI": str(fake)})
            self.assertTrue(Path(found).is_absolute())
            self.assertTrue(Path(found).samefile(fake))

    def test_p03_missing_override_does_not_fall_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            fallback = write_help_cli(home / ".stepcode" / "bin", FULL_CONTROLLED_HELP)
            bin_dir = root / "bin"
            write_help_cli(bin_dir, FULL_CONTROLLED_HELP)
            env = {
                "PATH": str(bin_dir),
                "HOME": str(home),
                "USERPROFILE": str(home),
                "STEP_ROUTER_STEP_CLI": str(root / "missing-step"),
            }
            self.assertIsNone(step_code.find_step_cli(env))
            self.assertTrue(fallback.exists())

    def test_p04_relative_which_result_is_fixed_before_probe_cwd_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "project"
            fake = write_help_cli(project / "tools", FULL_CONTROLLED_HELP)
            relative = Path(os.path.relpath(fake, project)).as_posix()
            with contextlib.chdir(project), patch.object(step_code.shutil, "which", return_value=relative):
                found = step_code.find_step_cli({"PATH": str(project / "tools")})
            self.assertTrue(Path(found).is_absolute())
            self.assertTrue(Path(found).samefile(fake))

    def test_p05_path_with_spaces_and_chinese_works_in_probes(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "工程 tools"
            fake = write_help_cli(project / "工具 bin", FULL_CONTROLLED_HELP)
            env = {"PATH": "", "STEP_ROUTER_STEP_CLI": str(fake)}
            found = step_code.find_step_cli(env)
            self.assertTrue(Path(found).samefile(fake))
            self.assertEqual(step_code.cli_version(found, env), "0.1.3")
            ok, missing = step_code.verify_controlled_cli_support(found, env)
            self.assertTrue(ok, missing)

    def test_p06_version_probe_capability_probe_and_launch_use_same_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "project"
            fake = write_help_cli(project / "tools", FULL_CONTROLLED_HELP)
            found = step_code.find_step_cli({"PATH": "", "STEP_ROUTER_STEP_CLI": str(fake)})
            commands = []
            def fake_run(cmd, **kwargs):
                commands.append(cmd[0])
                return subprocess.CompletedProcess(cmd, 0, "0.1.3\n" if "--version" in cmd else FULL_CONTROLLED_HELP, "")
            with patch.object(step_code.subprocess, "run", side_effect=fake_run):
                self.assertEqual(step_code.cli_version(found, {}), "0.1.3")
                ok, missing = step_code.verify_controlled_cli_support(found, {})
                self.assertTrue(ok, missing)
            self.assertEqual(commands, [found, found])
            class FakeProc:
                def wait(self):
                    return 0
            with patch.object(step_code.subprocess, "Popen", return_value=FakeProc()) as popen:
                self.assertEqual(step_code.run_step_cli(found, ["--version"], {}, project), 0)
            self.assertEqual(popen.call_args.args[0][0], found)

    def test_p07_capability_probe_uses_separate_temporary_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "project"
            project.mkdir()
            fake = write_help_cli(project / "tools", FULL_CONTROLLED_HELP)
            observed = {}
            def fake_run(cmd, **kwargs):
                observed["cwd"] = kwargs.get("cwd")
                observed["exists_during"] = Path(kwargs["cwd"]).is_dir()
                return subprocess.CompletedProcess(cmd, 0, FULL_CONTROLLED_HELP, "")
            with contextlib.chdir(project), patch.object(step_code.subprocess, "run", side_effect=fake_run):
                ok, missing = step_code.verify_controlled_cli_support(str(fake), {})
            self.assertTrue(ok, missing)
            self.assertNotEqual(Path(observed["cwd"]).resolve(), project.resolve())
            self.assertTrue(observed["exists_during"])
            self.assertFalse(Path(observed["cwd"]).exists())

    def test_p08_relative_path_launch_scenario_with_project_fake_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            fake = write_help_cli(project / "tools", FULL_CONTROLLED_HELP)
            relative = "./" + Path(os.path.relpath(fake, project)).as_posix()
            env = {
                "PATH": "",
                "STEP_ROUTER_HOME": str(root / "home"),
                "STEP_ROUTER_STEP_CLI": relative,
                "STEP_ROUTER_CONTROLLED_ENV": "1",
                "STEP_ROUTER_CODE_ENDPOINT": "http://127.0.0.1:19001/v1",
                "STEP_PLAN_API_KEY": SECRET,
            }
            with patch.object(step_code, "ROOT", root / "repo"), \
                    patch.object(service, "ensure_service", return_value=service.ServiceEndpoint("http://127.0.0.1:19001/v1", None)), \
                    contextlib.chdir(project):
                code = launcher.run_launch(launcher.parse_args(["--print", "hi"]), env)
            self.assertEqual(code, 0)
            self.assertTrue((root / "home" / "step-code" / "step-router.config.json").is_file())

    def test_p09_decoy_flag_prefixes_do_not_count_as_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = paths_for(Path(tmp) / "home")
            ensure_config(paths, "http://127.0.0.1:8899/v1")
            decoys = "--no-skills-cache --no-extensions-legacy --no-prompt-templates-preview --no-context-files-backup"
            with patch.object(step_code.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, decoys, "")):
                ok, missing = step_code.verify_controlled_cli_support("step", {})
            self.assertFalse(ok)
            self.assertEqual(missing, ["--no-skills", "--no-extensions", "--no-prompt-templates", "--no-context-files"])

    def test_p10_all_required_flags_with_only_similar_long_names_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = paths_for(Path(tmp) / "home")
            ensure_config(paths, "http://127.0.0.1:8899/v1")
            decoys = "--no-skills-extra --no-extensions-extra --no-prompt-templates-extra --no-context-files-extra"
            with patch.object(step_code.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, decoys, "")):
                ok, missing = step_code.verify_controlled_cli_support("step", {})
            self.assertFalse(ok)
            self.assertEqual(len(missing), 4)

    def test_p11_help_with_indentation_commas_and_descriptions_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = paths_for(Path(tmp) / "home")
            ensure_config(paths, "http://127.0.0.1:8899/v1")
            help_text = FULL_CONTROLLED_HELP + "  --no-skills-cache   A different option\n"
            with patch.object(step_code.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, help_text, "")):
                ok, missing = step_code.verify_controlled_cli_support("step", {})
            self.assertTrue(ok)
            self.assertEqual(missing, [])

    def test_p12_empty_nonzero_timeout_and_oserror_fail_closed(self):
        required = ["--no-skills", "--no-extensions", "--no-prompt-templates", "--no-context-files"]
        full = " ".join(required) + "\n"
        missing_context = "--no-skills --no-extensions --no-prompt-templates\n"
        decoys = "--no-skills-cache --no-extensions-legacy --no-prompt-templates-preview --no-context-files-backup\n"
        cases = [
            ("empty_stdout", {"return_value": subprocess.CompletedProcess([], 0, "", "")}, (False, [])),
            ("whitespace_stdout", {"return_value": subprocess.CompletedProcess([], 0, "   \r\n\t", "")}, (False, [])),
            ("none_stdout", {"return_value": subprocess.CompletedProcess([], 0, None, "")}, (False, [])),
            ("empty_stdout_full_stderr", {"return_value": subprocess.CompletedProcess([], 0, "", full)}, (False, [])),
            ("nonzero_full_stdout", {"return_value": subprocess.CompletedProcess([], 2, full, "")}, (False, [])),
            ("timeout", {"side_effect": subprocess.TimeoutExpired(["--help"], 15)}, (False, [])),
            ("oserror", {"side_effect": OSError("cannot execute")}, (False, [])),
            ("missing_context_files", {"return_value": subprocess.CompletedProcess([], 0, missing_context, "")}, (False, ["--no-context-files"])),
            ("decoys_only", {"return_value": subprocess.CompletedProcess([], 0, decoys, "")}, (False, required)),
            ("all_supported", {"return_value": subprocess.CompletedProcess([], 0, full, "")}, (True, [])),
        ]
        for name, outcome, expected in cases:
            with self.subTest(name=name), patch.object(step_code.subprocess, "run", **outcome):
                result = step_code.verify_controlled_cli_support("step", {})
            self.assertEqual(result, expected)

    def test_p13_controlled_flags_and_other_args_keep_order(self):
        args = build_cli_args(
            model=AUTO_MODEL, session="session-one",
            passthrough=("--tools", "read", "--extension", "guard.js", "--print", "hi"),
            controlled_env=True,
        )
        self.assertEqual(args, [
            "--model", AUTO_MODEL, "--session", "session-one",
            "--no-skills", "--no-extensions", "--no-prompt-templates", "--no-context-files",
            "--tools", "read", "--extension", "guard.js", "--print", "hi",
        ])

    def test_p15_bare_override_uses_path_lookup_not_cwd_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            cwd_fake = write_help_cli(project, FULL_CONTROLLED_HELP)
            path_dir = root / "bin"
            path_fake = write_help_cli(path_dir, FULL_CONTROLLED_HELP)
            env = {"PATH": str(path_dir), "STEP_ROUTER_STEP_CLI": "step"}
            with contextlib.chdir(project), patch.object(
                step_code.shutil, "which", return_value=str(path_fake),
            ) as which:
                found = step_code.find_step_cli(env)
            which.assert_called_once_with("step", path=str(path_dir))
            self.assertTrue(Path(found).is_absolute())
            self.assertTrue(Path(found).samefile(path_fake))
            self.assertFalse(Path(found).samefile(cwd_fake))

    def test_p16_posix_fake_cli_render_uses_builtin_printf_and_safe_quoting(self):
        tricky = (
            "Options:\n"
            "  --no-skills, -ns      keep 'single quotes', 100% literal $HOME, `tick`, and \\ slash\n"
            "  --no-extensions, -ne  Disable extension discovery\n"
            "  --no-prompt-templates, -np\n"
            "  --no-context-files, -nc\n"
        )
        script = render_posix_help_cli(tricky, version="0.1.3")
        self.assertTrue(script.startswith("#!/bin/sh\n"))
        self.assertIn("printf '%s' " + shlex.quote(tricky), script)
        self.assertIn("printf '%s\\n' 0.1.3", script)
        self.assertIn("|| exit 1", script)
        self.assertNotIn("cat <<", script)
        for tool in ("cat", "sed", "awk", "env"):
            self.assertNotRegex(script, rf"(?m)^\s*{tool}\b")
        self.assertEqual(shlex.split(shlex.quote(tricky)), [tricky])

    def test_p17_posix_fake_cli_outputs_help_with_empty_path(self):
        tricky = (
            "Options:\n"
            "  --no-skills, -ns      keep 'single quotes' and 100% literal $HOME `tick` \\ slash\n"
            "  --no-context-files, -nc\n"
        )
        if os.name == "nt":
            for text in (FULL_CONTROLLED_HELP, tricky):
                script = render_posix_help_cli(text)
                self.assertIn("printf '%s' " + shlex.quote(text), script)
                self.assertEqual(shlex.split(shlex.quote(text)), [text])
            return
        with tempfile.TemporaryDirectory() as tmp:
            for index, text in enumerate((FULL_CONTROLLED_HELP, tricky)):
                path = Path(tmp) / f"step-{index}"
                path.write_text(render_posix_help_cli(text), encoding="utf-8", newline="\n")
                path.chmod(0o700)
                version = subprocess.run(
                    [str(path), "--version"], capture_output=True, text=True,
                    encoding="utf-8", env={"PATH": ""},
                )
                self.assertEqual(version.returncode, 0, version.stderr)
                self.assertEqual(version.stdout, "0.1.3\n")
                help_result = subprocess.run(
                    [str(path), "--help"], capture_output=True, text=True,
                    encoding="utf-8", env={"PATH": ""},
                )
                self.assertEqual(help_result.returncode, 0, help_result.stderr)
                self.assertEqual(help_result.stdout, text)


if __name__ == "__main__":
    unittest.main()
