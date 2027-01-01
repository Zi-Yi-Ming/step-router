"""Isolated Step Code CLI configuration and process integration for ``sr``.

The launcher keeps its own Step Code namespace below a product root
(``%LOCALAPPDATA%\\StepRouter`` on Windows) and never reads or writes the
user's normal ``~/.stepcode`` files.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Mapping, Sequence

from .settings import native_model_id

PROVIDER_ID = "step-router-local"
PROVIDER_NAME = "Step Router Local"
PLACEHOLDER_API_KEY = "step-router-local"
AUTO_MODEL = "step-router"
STEP5_MODEL = "step-5-explicit"
FLASH_MODEL = "step-3.7-flash-explicit"
REQUIRED_MODELS = (AUTO_MODEL, STEP5_MODEL, FLASH_MODEL)
MODEL_ALIASES = {
    "auto": AUTO_MODEL,
    "step-router": AUTO_MODEL,
    "step5": STEP5_MODEL,
    "step-5-explicit": STEP5_MODEL,
    "flash": FLASH_MODEL,
    "step-3.7-flash-explicit": FLASH_MODEL,
}
MODEL_DISPLAY_NAMES = {
    AUTO_MODEL: "Step Router Auto",
    STEP5_MODEL: "Step 5 (Routed)",
    FLASH_MODEL: "Step 3.7 Flash (Routed)",
}
# Conservative client-side limits. They match Step Code's own defaults for
# custom providers and are not a measurement of upstream model limits.
DEFAULT_CONTEXT_WINDOW = 128_000
DEFAULT_MAX_TOKENS = 16_384
ANTHROPIC_COMPAT = {
    "supportsEagerToolInputStreaming": False,
    "supportsLongCacheRetention": True,
    "sendSessionAffinityHeaders": True,
    "supportsCacheControlOnTools": True,
    "supportsTemperature": False,
}
PRODUCT_HOME_ENV = "STEP_ROUTER_HOME"
ENDPOINT_ENV = "STEP_ROUTER_CODE_ENDPOINT"
STEP_CLI_ENV = "STEP_ROUTER_STEP_CLI"
CONTROLLED_ENV_ENV = "STEP_ROUTER_CONTROLLED_ENV"
CONTROLLED_ISOLATION_FLAGS = (
    "--no-skills",
    "--no-extensions",
    "--no-prompt-templates",
    "--no-context-files",
)
ROOT = Path(__file__).resolve().parents[1]

# Inherited Step-specific variables that could redirect the CLI to another
# provider, endpoint, credential store, session directory, approval policy,
# update channel, or telemetry endpoint. Filtering by prefix keeps unrelated
# development variables (PATH, proxies, Git, Python, Node.js, ...) intact.
CLI_ENV_PREFIXES = ("STEP_", "STEPCODE_", "STEPTHESIS_", "STEPFUN_", "STEPCLI_", "AI_AGENT")
PROBE_ENDPOINT = "http://127.0.0.1:8899/v1"


def is_cli_env_name(name: str) -> bool:
    return name.startswith(CLI_ENV_PREFIXES)


def controlled_env_enabled(env: Mapping[str, str]) -> bool:
    return env.get(CONTROLLED_ENV_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


class ConfigError(RuntimeError):
    """Raised when the isolated Step Code configuration is unsafe to use."""


class CliLaunchError(RuntimeError):
    """Raised when the Step Code CLI process cannot be started."""


@dataclass(frozen=True)
class ProductPaths:
    root: Path
    step_code_root: Path
    config_path: Path
    agent_dir: Path
    sessions_dir: Path
    runtime_root: Path
    runtime_config_dir: Path
    lock_path: Path
    session_models_path: Path


@dataclass(frozen=True)
class ConfigStatus:
    kind: str
    message: str


def default_product_root(env: Mapping[str, str]) -> Path:
    if os.name == "nt":
        base = env.get("LOCALAPPDATA") or env.get("APPDATA")
        if base:
            return Path(base) / "StepRouter"
        return Path.home() / "AppData" / "Local" / "StepRouter"
    base = env.get("XDG_DATA_HOME")
    if base:
        return Path(base) / "step-router"
    return Path.home() / ".local" / "share" / "step-router"


def resolve_product_root(env: Mapping[str, str]) -> Path:
    override = env.get(PRODUCT_HOME_ENV, "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return default_product_root(env)


def product_paths(root: Path) -> ProductPaths:
    root = Path(root)
    step_code_root = root / "step-code"
    runtime_root = root / "runtime"
    return ProductPaths(
        root=root,
        step_code_root=step_code_root,
        config_path=step_code_root / "step-router.config.json",
        agent_dir=step_code_root / "agent",
        sessions_dir=step_code_root / "agent" / "sessions",
        runtime_root=runtime_root,
        runtime_config_dir=runtime_root / "config",
        lock_path=runtime_root / "step-router.lock",
        session_models_path=runtime_root / "session-models.json",
    )


@contextmanager
def file_lock(path: Path, timeout: float = 120.0, poll: float = 0.1) -> Iterator[None]:
    """Cross-process exclusive lock that is released if the holder crashes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+b")
    locked = False
    try:
        deadline = time.monotonic() + timeout
        if os.name == "nt":
            import msvcrt

            while True:
                try:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    locked = True
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"timed out waiting for lock {path}")
                    time.sleep(poll)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            locked = True
        yield
    finally:
        if locked:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        handle.close()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _model_entry(model_id: str, *, adaptive_thinking: bool = False, extended_effort: bool = False) -> dict:
    compat = dict(ANTHROPIC_COMPAT)
    if adaptive_thinking:
        compat["forceAdaptiveThinking"] = True
    entry = {
        "id": model_id,
        "model": model_id,
        "name": MODEL_DISPLAY_NAMES[model_id],
        "reasoning": True,
        "input": ["text"],
        "contextWindow": DEFAULT_CONTEXT_WINDOW,
        "maxTokens": DEFAULT_MAX_TOKENS,
        "compat": compat,
    }
    if extended_effort:
        # Only the fixed Step 5 alias advertises the extended effort levels.
        entry["thinkingLevelMap"] = {"xhigh": "xhigh", "max": "max"}
    return entry


def model_entries() -> list[dict]:
    return [
        # Auto can route to either upstream model. Adaptive thinking is the
        # request shape Step 5 accepts; extended effort stays Step 5-only.
        _model_entry(AUTO_MODEL, adaptive_thinking=True),
        _model_entry(STEP5_MODEL, adaptive_thinking=True, extended_effort=True),
        _model_entry(FLASH_MODEL),
    ]


def build_provider_config(endpoint: str) -> dict:
    return {
        "name": PROVIDER_NAME,
        "api": "anthropic-messages",
        "baseUrl": endpoint.rstrip("/"),
        "apiKey": PLACEHOLDER_API_KEY,
        "models": model_entries(),
    }


def _load_config_document(path: Path) -> dict:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"{path} is not valid JSON ({exc.msg} at line {exc.lineno}). "
            "Fix the file or delete it so Step Router can regenerate it."
        ) from exc
    if not isinstance(document, dict):
        raise ConfigError(
            f"{path} must contain a JSON object. Fix the file or delete it so Step Router can regenerate it."
        )
    return document


def config_status(paths: ProductPaths, endpoint: str) -> ConfigStatus:
    """Read-only check of the isolated configuration against ``endpoint``."""
    if not paths.config_path.exists():
        return ConfigStatus("missing", "isolated Step Code configuration does not exist yet")
    try:
        document = _load_config_document(paths.config_path)
    except ConfigError as exc:
        return ConfigStatus("invalid", str(exc))
    providers = document.get("providers")
    if providers is not None and not isinstance(providers, dict):
        return ConfigStatus(
            "invalid",
            f"{paths.config_path}: providers must be a JSON object. Fix the file or delete it so Step Router can regenerate it.",
        )
    extra = sorted(set(providers or {}) - {PROVIDER_ID})
    if extra:
        return ConfigStatus(
            "conflict",
            f"{paths.config_path} contains unexpected providers ({', '.join(extra)}). "
            "Step Router manages the providers section; remove them or delete the file to regenerate it.",
        )
    desired = dict(document)
    desired["providers"] = {PROVIDER_ID: build_provider_config(endpoint)}
    if desired == document:
        return ConfigStatus("ok", "isolated Step Code configuration is ready")
    return ConfigStatus("outdated", "isolated Step Code configuration needs updating for the current router endpoint")


def ensure_config(paths: ProductPaths, endpoint: str) -> bool:
    """Create or update the isolated config. Returns True when a file was written."""
    paths.runtime_root.mkdir(parents=True, exist_ok=True)
    paths.agent_dir.mkdir(parents=True, exist_ok=True)
    with file_lock(paths.lock_path):
        status = config_status(paths, endpoint)
        if status.kind in {"invalid", "conflict"}:
            raise ConfigError(status.message)
        if status.kind == "ok":
            return False
        document = {} if status.kind == "missing" else _load_config_document(paths.config_path)
        updated = dict(document)
        updated["providers"] = {PROVIDER_ID: build_provider_config(endpoint)}
        atomic_write_text(paths.config_path, json.dumps(updated, indent=2, ensure_ascii=False) + "\n")
        return True


def build_cli_env(
    base_env: Mapping[str, str],
    paths: ProductPaths,
    *,
    session_dir: Path | None = None,
    controlled_env: bool = False,
) -> dict[str, str]:
    """Build the only environment used for Step Code CLI child processes."""
    env = {key: value for key, value in base_env.items() if not is_cli_env_name(key)}
    step_code_root = paths.step_code_root.resolve()
    env["STEP_CODING_AGENT_DIR"] = str(paths.agent_dir.resolve())
    env["STEPCODE_CONFIG_PATH"] = str(paths.config_path.resolve())
    env["STEPCODE_AUTH_PATH"] = str(step_code_root / "auth.json")
    # Keep the CLI from migrating the user's real ~/.stepcode/auth.json and from
    # reading or writing ~/.stepcode/plugins, marketplaces, device-id or logs.
    env["STEPCODE_LEGACY_AUTH_PATH"] = str(step_code_root / "legacy-auth.json")
    env["STEPCODE_STORAGE_ROOT_DIR"] = str(step_code_root)
    env["STEPCODE_ENTRYPOINT"] = "1"
    env["STEP_PROVIDER"] = PROVIDER_ID
    env["STEP_MODEL"] = AUTO_MODEL
    env["STEPCODE_DISABLE_TELEMETRY"] = "1"
    env["STEPCODE_DISABLE_UPDATE_CHECK"] = "1"
    env["STEPCODE_DISABLE_TUI_UPDATE_CHECK"] = "1"
    env["STEPCODE_DISABLE_PI_SERVICES"] = "1"
    # The workflow capability injects a trailing system-reminder user message.
    # The Router keyword signal evaluates the last user message, so that
    # reminder would hide the real prompt from automatic routing. Disabling the
    # native workflow capability keeps the user prompt last; `step` is unaffected.
    env["STEP_DISABLE_WORKFLOW"] = "1"
    if session_dir is not None:
        env["STEP_CODING_AGENT_SESSION_DIR"] = str(Path(session_dir).resolve())
    if controlled_env:
        controlled_home = (paths.step_code_root / "controlled-home").resolve()
        home_dirs = {
            "HOME": controlled_home,
            "USERPROFILE": controlled_home,
            "XDG_CONFIG_HOME": controlled_home / ".config",
            "XDG_DATA_HOME": controlled_home / ".local" / "share",
            "XDG_CACHE_HOME": controlled_home / ".cache",
            "APPDATA": controlled_home / "AppData" / "Roaming",
            "LOCALAPPDATA": controlled_home / "AppData" / "Local",
        }
        for name, directory in home_dirs.items():
            directory.mkdir(parents=True, exist_ok=True)
            env[name] = str(directory)
        if os.name == "nt":
            drive, tail = os.path.splitdrive(str(controlled_home))
            env["HOMEDRIVE"] = drive
            env["HOMEPATH"] = tail
    for name in ("NO_PROXY", "no_proxy"):
        parts = [part.strip() for part in env.get(name, "").split(",") if part.strip()]
        for host in ("127.0.0.1", "localhost", "::1"):
            if host not in parts:
                parts.append(host)
        env[name] = ",".join(parts)
    return env


def _absolute_existing_file(raw: str, base: Path) -> str | None:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = base / path
    candidate = Path(os.path.abspath(os.path.normpath(str(path))))
    try:
        return str(candidate) if candidate.is_file() else None
    except OSError:
        return None


def _which_absolute(name: str, env: Mapping[str, str], cwd: Path) -> str | None:
    found = shutil.which(name, path=env.get("PATH"))
    return _absolute_existing_file(found, cwd) if found else None


def find_step_cli(env: Mapping[str, str]) -> str | None:
    override = env.get(STEP_CLI_ENV, "").strip()
    cwd = Path.cwd()
    if override:
        has_separator = any(separator in override for separator in (os.sep, "/", "\\")) or Path(override).is_absolute()
        if has_separator:
            return _absolute_existing_file(override, cwd)
        return _which_absolute(override, env, cwd)
    found = _which_absolute("step", env, cwd)
    if found:
        return found
    home = Path(env.get("USERPROFILE") or env.get("HOME") or str(Path.home())).expanduser()
    if not home.is_absolute():
        home = cwd / home
    for candidate in (home / ".stepcode" / "bin" / "step.exe", home / ".stepcode" / "bin" / "step"):
        resolved = _absolute_existing_file(str(candidate), cwd)
        if resolved:
            return resolved
    return None


def _stable_cli_path(cli_path: str) -> str:
    path = Path(cli_path).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return os.path.abspath(os.path.normpath(str(path)))


def cli_version(cli_path: str, env: Mapping[str, str]) -> str | None:
    """Read ``step --version`` in a fully isolated temporary namespace."""
    cli_path = _stable_cli_path(cli_path)
    with tempfile.TemporaryDirectory(prefix="step-router-cli-", ignore_cleanup_errors=True) as tmp:
        temp_root = Path(tmp)
        temp_paths = product_paths(temp_root / "home")
        temp_paths.step_code_root.mkdir(parents=True, exist_ok=True)
        temp_paths.agent_dir.mkdir(parents=True, exist_ok=True)
        try:
            ensure_config(temp_paths, PROBE_ENDPOINT)
        except (ConfigError, OSError):
            return None
        probe_env = build_cli_env(env, temp_paths, session_dir=temp_paths.sessions_dir)
        try:
            result = subprocess.run(
                [cli_path, "--version"], capture_output=True, text=True,
                encoding="utf-8", errors="replace", env=probe_env,
                cwd=str(temp_root), timeout=15,
            )
        except (OSError, subprocess.SubprocessError):
            return None
    if result.returncode != 0:
        return None
    for line in result.stdout.splitlines():
        value = line.strip()
        if re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z._+-]{0,40}", value):
            return value
    return None


def verify_controlled_cli_support(cli_path: str, env: Mapping[str, str]) -> tuple[bool, list[str]]:
    """Require the installed CLI to support every controlled-isolation flag."""
    cli_path = _stable_cli_path(cli_path)
    with tempfile.TemporaryDirectory(prefix="step-router-controlled-probe-", ignore_cleanup_errors=True) as tmp:
        temp_root = Path(tmp)
        temp_paths = product_paths(temp_root / "home")
        temp_paths.step_code_root.mkdir(parents=True, exist_ok=True)
        temp_paths.agent_dir.mkdir(parents=True, exist_ok=True)
        try:
            ensure_config(temp_paths, PROBE_ENDPOINT)
        except (ConfigError, OSError):
            return False, []
        probe_env = build_cli_env(
            env, temp_paths, session_dir=temp_paths.sessions_dir, controlled_env=True,
        )
        try:
            result = subprocess.run(
                [cli_path, "--help"], capture_output=True, text=True,
                encoding="utf-8", errors="replace", env=probe_env,
                cwd=str(temp_root), timeout=15,
            )
        except (OSError, subprocess.SubprocessError):
            return False, []
    stdout = result.stdout or ""
    if result.returncode != 0 or not stdout.strip():
        return False, []
    options = set(re.findall(r"(?<![\w-])(--[A-Za-z0-9][A-Za-z0-9-]*)(?![\w=-])", stdout))
    missing = [flag for flag in CONTROLLED_ISOLATION_FLAGS if flag not in options]
    return not missing, missing


def build_cli_args(
    *,
    model: str | None = None,
    continue_session: bool = False,
    resume: bool = False,
    session: str | None = None,
    passthrough: Sequence[str] = (),
    controlled_env: bool = False,
) -> list[str]:
    args: list[str] = []
    if model is not None:
        args.extend(["--model", model])
    if continue_session:
        args.append("--continue")
    if session is not None:
        args.extend(["--session", session])
    if controlled_env:
        args.extend(CONTROLLED_ISOLATION_FLAGS)
    args.extend(passthrough)
    if resume:
        # Keep --resume last so a following positional message cannot be
        # consumed as its optional session value.
        args.append("--resume")
    return args


def run_step_cli(cli_path: str, args: Sequence[str], env: Mapping[str, str], cwd: Path) -> int:
    cli_path = _stable_cli_path(cli_path)
    command = [cli_path, *args]
    try:
        process = subprocess.Popen(command, cwd=str(cwd), env=dict(env))
    except OSError as exc:
        raise CliLaunchError(f"failed to launch Step Code CLI {cli_path}: {exc}") from exc
    try:
        return process.wait()
    except KeyboardInterrupt:
        # The console delivers Ctrl+C to the whole process group; let the CLI
        # unwind and report its own exit code before falling back to termination.
        try:
            return process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                return process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                return process.wait()


SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")


def normalize_project_path(cwd: Path) -> str:
    text = os.path.abspath(os.path.normpath(str(cwd)))
    if os.name == "nt":
        text = os.path.normcase(text)
    return text


def project_key(paths: ProductPaths, cwd: Path) -> str:
    return hashlib.sha256(normalize_project_path(cwd).encode("utf-8")).hexdigest()[:24]


def session_dir_for_cwd(paths: ProductPaths, cwd: Path) -> Path:
    """Product-specific per-project session directory.

    Step Code's native ``--<encoded-cwd>--`` naming is lossy (``foo-bar`` and
    ``foo\\bar`` collide), so the launcher uses a stable hash of the normalized
    project path instead. The native SessionManager still owns the files.
    """
    return paths.sessions_dir / f"p-{project_key(paths, cwd)}"


def native_session_dir(paths: ProductPaths, cwd: Path) -> Path:
    """Step Code's lossy default encoding, used only to find legacy sessions."""
    resolved = os.path.abspath(os.path.normpath(str(cwd)))
    safe = re.sub(r"^[/\\]", "", resolved)
    safe = re.sub(r"[/\\:]", "-", safe)
    return paths.sessions_dir / f"--{safe}--"


def ensure_project_session_dir(paths: ProductPaths, cwd: Path) -> Path:
    """Create the per-project session directory and copy matching legacy sessions."""
    target = session_dir_for_cwd(paths, cwd)
    target.mkdir(parents=True, exist_ok=True)
    marker = target / ".legacy-imported"
    if marker.exists():
        return target
    legacy = native_session_dir(paths, cwd)
    try:
        if legacy.is_dir() and legacy.resolve() != target.resolve():
            for path in sorted(legacy.glob("*.jsonl")):
                if not path.is_file():
                    continue
                header = _session_header(path)
                if not header or not isinstance(header.get("id"), str):
                    continue
                if not _session_cwd_matches(header, cwd):
                    continue
                destination = target / path.name
                if not destination.exists():
                    shutil.copy2(path, destination)
        atomic_write_text(marker, "1\n")
    except OSError:
        pass
    return target


def _iter_session_entries(path: Path) -> Iterator[dict]:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(entry, dict):
                    yield entry
    except OSError:
        return


def _session_header(path: Path) -> dict | None:
    for entry in _iter_session_entries(path):
        if entry.get("type") == "session" and isinstance(entry.get("id"), str):
            return entry
        return None
    return None


def _session_cwd_matches(header: Mapping[str, object], cwd: Path) -> bool:
    raw = header.get("cwd")
    if not isinstance(raw, str) or not raw.strip():
        return False
    try:
        return normalize_project_path(Path(raw)) == normalize_project_path(cwd)
    except OSError:
        return False


@dataclass(frozen=True)
class SessionRef:
    path: Path
    session_id: str


def session_ref_is_current(ref: SessionRef) -> bool:
    try:
        header = _session_header(ref.path)
    except OSError:
        return False
    return bool(header and header.get("id") == ref.session_id)


@dataclass(frozen=True)
class RestoreChoice:
    model: str | None
    saved: str | None
    source: str


@dataclass(frozen=True)
class RecoveryGuard:
    model_change_id: str | None
    requested_model: str
    previous_resolved_model: str | None
    has_previous_resolved_model: bool


def list_project_sessions(paths: ProductPaths, cwd: Path) -> list[SessionRef]:
    directory = session_dir_for_cwd(paths, cwd)
    if not directory.is_dir():
        return []
    try:
        candidates = sorted(directory.glob("*.jsonl"))
    except OSError:
        return []
    sessions: list[SessionRef] = []
    for path in candidates:
        if not path.is_file():
            continue
        header = _session_header(path)
        if not header or not isinstance(header.get("id"), str) or not header["id"].strip():
            continue
        if not _session_cwd_matches(header, cwd):
            continue
        sessions.append(SessionRef(path, header["id"].strip()))
    return sessions


def latest_project_session(paths: ProductPaths, cwd: Path) -> SessionRef | None:
    sessions = list_project_sessions(paths, cwd)
    if not sessions:
        return None

    def sort_key(ref: SessionRef) -> tuple[int, str]:
        try:
            return (-ref.path.stat().st_mtime_ns, ref.path.name)
        except OSError:
            return (0, ref.path.name)

    return min(sessions, key=sort_key)


def find_project_session(
    paths: ProductPaths, cwd: Path, session_id: str,
) -> tuple[SessionRef | None, list[SessionRef]]:
    sessions = list_project_sessions(paths, cwd)
    exact = [ref for ref in sessions if ref.session_id == session_id]
    if exact:
        return exact[0], []
    prefix = [ref for ref in sessions if ref.session_id.startswith(session_id)]
    if len(prefix) == 1:
        return prefix[0], []
    if len(prefix) > 1:
        return None, prefix
    return None, []


def _leaf_entries(path: Path) -> list[dict]:
    entries = [entry for entry in _iter_session_entries(path) if entry.get("type") != "session"]
    if not entries:
        return []
    by_id = {entry.get("id"): entry for entry in entries if isinstance(entry.get("id"), str)}
    chain: list[dict] = []
    seen: set = set()
    current: dict | None = entries[-1]
    while isinstance(current, dict):
        identifier = current.get("id")
        if identifier is not None:
            if identifier in seen:
                break
            seen.add(identifier)
        chain.append(current)
        parent_id = current.get("parentId")
        if not isinstance(parent_id, str):
            break
        current = by_id.get(parent_id)
    chain.reverse()
    return chain


def _parse_timestamp(value: object) -> int | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp() * 1000)


def _leaf_model_state(entries: Sequence[dict]) -> tuple[str | None, int | None, str | None, str | None]:
    changed = None
    changed_at = None
    changed_id = None
    assistant = None
    for entry in entries:
        kind = entry.get("type")
        if kind == "model_change":
            provider = entry.get("provider")
            value = entry.get("modelId")
            if provider == PROVIDER_ID and isinstance(value, str) and value in (AUTO_MODEL, STEP5_MODEL, FLASH_MODEL):
                changed = value
                changed_at = _parse_timestamp(entry.get("timestamp"))
                changed_id = entry.get("id") if isinstance(entry.get("id"), str) else None
            else:
                changed = None
                changed_at = None
                changed_id = None
            # Only assistant messages after the latest model_change can reflect
            # an explicit override that was not recorded natively.
            assistant = None
        elif kind == "message":
            message = entry.get("message")
            if isinstance(message, dict) and message.get("role") == "assistant":
                if message.get("errorMessage") or message.get("stopReason") not in {
                    "stop", "end_turn", "stop_sequence",
                }:
                    continue
                content = message.get("content")
                if isinstance(content, list) and any(
                    isinstance(block, dict) and block.get("type") in {"toolCall", "tool_use"}
                    for block in content
                ):
                    continue
                value = message.get("model")
                if isinstance(value, str) and value.strip():
                    assistant = value.strip()
    return changed, changed_at, changed_id, assistant


def _restore_alias(model_id: str | None, router_env: Mapping[str, str]) -> str | None:
    if not model_id:
        return None
    if model_id in (AUTO_MODEL, STEP5_MODEL, FLASH_MODEL):
        return model_id
    try:
        step5_id = native_model_id(router_env, "step5")
        flash_id = native_model_id(router_env, "step37-flash")
    except ValueError:
        step5_id, flash_id = "step-5", "step-3.7-flash"
    if model_id == step5_id:
        return STEP5_MODEL
    if model_id == flash_id:
        return FLASH_MODEL
    return None


def _session_models_document(paths: ProductPaths) -> dict:
    try:
        document = json.loads(paths.session_models_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"version": 1, "projects": {}}
    if not isinstance(document, dict) or not isinstance(document.get("projects"), dict):
        return {"version": 1, "projects": {}}
    return document


def load_session_preference(paths: ProductPaths, cwd: Path, session_id: str) -> tuple[str, int] | None:
    document = _session_models_document(paths)
    project = document["projects"].get(project_key(paths, cwd))
    if not isinstance(project, dict):
        return None
    entry = project.get(session_id)
    if not isinstance(entry, dict):
        return None
    model = entry.get("model")
    recorded_at = entry.get("recordedAt")
    if model not in (AUTO_MODEL, STEP5_MODEL, FLASH_MODEL) or not isinstance(recorded_at, int):
        return None
    return model, recorded_at


def load_session_recovery_guard(
    paths: ProductPaths, cwd: Path, session_id: str,
) -> RecoveryGuard | None:
    document = _session_models_document(paths)
    guards = document.get("recoveryGuards")
    if not isinstance(guards, dict):
        return None
    project = guards.get(project_key(paths, cwd))
    if not isinstance(project, dict):
        return None
    entry = project.get(session_id)
    if not isinstance(entry, dict):
        return None
    model_change_id = entry.get("modelChangeId")
    requested_model = entry.get("requestedModel")
    if model_change_id is not None and not isinstance(model_change_id, str):
        return None
    if requested_model not in (AUTO_MODEL, STEP5_MODEL, FLASH_MODEL):
        return None
    previous = entry.get("previousResolvedModel")
    has_previous = "previousResolvedModel" in entry and (
        previous is None or previous in (AUTO_MODEL, STEP5_MODEL, FLASH_MODEL)
    )
    return RecoveryGuard(
        model_change_id=model_change_id,
        requested_model=requested_model,
        previous_resolved_model=previous if has_previous else None,
        has_previous_resolved_model=has_previous,
    )


def _bounded_session_entries(project: dict, limit: int = 100) -> dict:
    if len(project) <= limit:
        return project
    return dict(sorted(
        project.items(),
        key=lambda item: item[1].get("recordedAt", 0) if isinstance(item[1], dict) else 0,
        reverse=True,
    )[:limit])


def record_session_recovery_guard(
    paths: ProductPaths,
    cwd: Path,
    session_id: str,
    *,
    model_change_id: str | None,
    requested_model: str,
    previous_resolved_model: str | None = None,
    recorded_at: int,
) -> None:
    """Protect a session from assistant fallback until its override commits."""
    if not session_id or requested_model not in (AUTO_MODEL, STEP5_MODEL, FLASH_MODEL):
        return
    if previous_resolved_model not in (None, AUTO_MODEL, STEP5_MODEL, FLASH_MODEL):
        raise ValueError("invalid previous resolved model")
    paths.runtime_root.mkdir(parents=True, exist_ok=True)
    with file_lock(paths.lock_path):
        document = _session_models_document(paths)
        guards = document.get("recoveryGuards")
        if not isinstance(guards, dict):
            guards = {}
            document["recoveryGuards"] = guards
        key = project_key(paths, cwd)
        project = guards.get(key)
        if not isinstance(project, dict):
            project = {}
            guards[key] = project
        project[session_id] = {
            "modelChangeId": model_change_id,
            "previousResolvedModel": previous_resolved_model,
            "requestedModel": requested_model,
            "recordedAt": int(recorded_at),
        }
        guards[key] = _bounded_session_entries(project)
        document["version"] = 1
        atomic_write_text(paths.session_models_path, json.dumps(document, indent=2, ensure_ascii=False) + "\n")


def session_model_change_id(path: Path) -> str | None:
    return _leaf_model_state(_leaf_entries(path))[2]


def record_session_preference(
    paths: ProductPaths,
    cwd: Path,
    session_id: str,
    model: str,
    *,
    recorded_at: int,
    recovery_recorded_at: int | None = None,
) -> None:
    """Persist the last explicit model choice for one project session.

    Only the router alias and timestamp are stored: no prompts, responses,
    tool results, credentials, or session content.
    """
    if model not in (AUTO_MODEL, STEP5_MODEL, FLASH_MODEL) or not session_id:
        return
    paths.runtime_root.mkdir(parents=True, exist_ok=True)
    with file_lock(paths.lock_path):
        document = _session_models_document(paths)
        projects = document.get("projects")
        if not isinstance(projects, dict):
            projects = {}
            document["projects"] = projects
        key = project_key(paths, cwd)
        project = projects.get(key)
        if not isinstance(project, dict):
            project = {}
            projects[key] = project
        project[session_id] = {"model": model, "recordedAt": int(recorded_at)}
        projects[key] = _bounded_session_entries(project)
        guards = document.get("recoveryGuards")
        if isinstance(guards, dict):
            guarded_project = guards.get(key)
            if isinstance(guarded_project, dict):
                guard = guarded_project.get(session_id)
                if isinstance(guard, dict) and guard.get("recordedAt") == recovery_recorded_at:
                    guarded_project.pop(session_id, None)
                if not guarded_project:
                    guards.pop(key, None)
            if not guards:
                document.pop("recoveryGuards", None)
        document["version"] = 1
        atomic_write_text(paths.session_models_path, json.dumps(document, indent=2, ensure_ascii=False) + "\n")


def session_completed_turn(path: Path, start_offset: int) -> bool:
    """Return whether every appended interactive turn reached a valid final reply."""
    try:
        size = path.stat().st_size
    except OSError:
        return False
    if size <= start_offset:
        return False
    try:
        with path.open("rb") as handle:
            handle.seek(start_offset)
            chunk = handle.read().decode("utf-8")
    except OSError:
        return False
    except UnicodeDecodeError:
        return False
    completed = False
    open_turn = False
    pending_tools: set[str] = set()
    pending_unknown_tool = False

    def tool_call_ids(message: Mapping[str, object]) -> list[str]:
        content = message.get("content")
        blocks = content if isinstance(content, list) else []
        identifiers: list[str] = []
        for block in blocks:
            if not isinstance(block, dict) or block.get("type") not in {"toolCall", "tool_use"}:
                continue
            identifier = block.get("id")
            if isinstance(identifier, str) and identifier:
                identifiers.append(identifier)
        return identifiers

    def tool_result_ids(message: Mapping[str, object], role: object) -> list[str]:
        if role == "toolResult":
            identifier = message.get("toolCallId")
            return [identifier] if isinstance(identifier, str) and identifier else []
        if role == "tool":
            identifier = message.get("toolCallId", message.get("tool_call_id"))
            return [identifier] if isinstance(identifier, str) and identifier else []
        content = message.get("content")
        blocks = content if isinstance(content, list) else []
        identifiers: list[str] = []
        for block in blocks:
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                continue
            identifier = block.get("tool_use_id")
            if isinstance(identifier, str) and identifier:
                identifiers.append(identifier)
        return identifiers

    for line in chunk.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            return False
        if not isinstance(entry, dict) or entry.get("type") != "message":
            continue
        message = entry.get("message")
        if not isinstance(message, dict):
            return False
        role = message.get("role")
        if role == "user":
            result_ids = tool_result_ids(message, role)
            if result_ids:
                if not pending_tools and not pending_unknown_tool:
                    return False
                for identifier in result_ids:
                    if pending_unknown_tool:
                        continue
                    if identifier not in pending_tools:
                        return False
                    pending_tools.remove(identifier)
                if not pending_tools:
                    pending_unknown_tool = False
            else:
                if pending_tools or pending_unknown_tool:
                    return False
                open_turn = True
            continue
        if role in {"toolResult", "tool"}:
            result_ids = tool_result_ids(message, role)
            if not result_ids:
                return False
            if not pending_tools and not pending_unknown_tool:
                return False
            for identifier in result_ids:
                if pending_unknown_tool:
                    continue
                if identifier not in pending_tools:
                    return False
                pending_tools.remove(identifier)
            if not pending_tools:
                pending_unknown_tool = False
            continue
        if role != "assistant":
            continue
        if message.get("errorMessage"):
            return False
        stop_reason = message.get("stopReason")
        if stop_reason not in {"stop", "end_turn", "stop_sequence", "toolUse"}:
            return False
        if stop_reason == "toolUse":
            identifiers = tool_call_ids(message)
            if len(identifiers) != len(set(identifiers)):
                return False
            if identifiers:
                pending_tools.update(identifiers)
            else:
                pending_unknown_tool = True
            continue
        if tool_call_ids(message):
            return False
        if pending_tools or pending_unknown_tool:
            return False
        completed = True
        open_turn = False
    return completed and not open_turn and not pending_tools and not pending_unknown_tool


def session_model_change_allows(path: Path, start_offset: int, requested_model: str) -> bool:
    """Reject a stale launch model when the CLI changed models during the run."""
    try:
        with path.open("rb") as handle:
            handle.seek(start_offset)
            chunk = handle.read().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    seen_change = False
    latest = None
    for line in chunk.splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            return False
        if isinstance(entry, dict) and entry.get("type") == "model_change":
            seen_change = True
            latest = entry.get("modelId")
    return not seen_change or latest == requested_model


def resolve_restore_choice(
    paths: ProductPaths,
    cwd: Path,
    ref: SessionRef,
    *,
    router_env: Mapping[str, str] | None = None,
) -> RestoreChoice:
    entries = _leaf_entries(ref.path)
    changed, changed_at, changed_id, assistant = _leaf_model_state(entries)
    env = router_env or {}
    preference = load_session_preference(paths, cwd, ref.session_id)
    if preference is not None:
        model, recorded_at = preference
        if changed is None or changed_at is None or recorded_at >= changed_at:
            return RestoreChoice(model, model, "preference")
    guard = load_session_recovery_guard(paths, cwd, ref.session_id)
    guard_active = guard is not None and guard.model_change_id == changed_id
    if guard_active and guard.has_previous_resolved_model:
        if guard.previous_resolved_model is not None:
            return RestoreChoice(
                guard.previous_resolved_model,
                guard.previous_resolved_model,
                "recovery_guard",
            )
        return RestoreChoice(None, None, "recovery_guard")
    if changed is not None:
        assistant_alias = _restore_alias(assistant, env)
        if not guard_active and changed != AUTO_MODEL and assistant_alias is not None and assistant_alias != changed:
            # Legacy explicit override recorded only on the assistant message.
            return RestoreChoice(assistant_alias, assistant, "assistant")
        return RestoreChoice(changed, changed, "model_change")
    assistant_alias = None if guard_active else _restore_alias(assistant, env)
    if assistant_alias is not None:
        return RestoreChoice(assistant_alias, assistant, "assistant")
    return RestoreChoice(None, assistant, "none")


def resolve_restore_model(
    paths: ProductPaths,
    cwd: Path,
    *,
    session: str | None = None,
    router_env: Mapping[str, str] | None = None,
    session_ref: SessionRef | None = None,
) -> RestoreChoice:
    """Resolve the requested router model for a restored session.

    Step Code records the response's model (the upstream provider model behind
    the Router) on assistant messages and prefers it over the requested alias
    when restoring. The launcher combines the leaf's router ``model_change``
    with its own minimal per-session preference record (explicit overrides made
    on restore) and passes the router alias explicitly. Session files are
    never modified.
    """
    ref = session_ref
    if ref is None:
        if session is not None:
            match, _ambiguous = find_project_session(paths, cwd, session)
            if match is None:
                return RestoreChoice(None, None, "none")
            ref = match
        else:
            ref = latest_project_session(paths, cwd)
            if ref is None:
                return RestoreChoice(None, None, "none")
    return resolve_restore_choice(paths, cwd, ref, router_env=router_env)
