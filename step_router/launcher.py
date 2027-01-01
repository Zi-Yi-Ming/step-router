"""The ``sr`` command: run the native Step Code CLI through Step Router."""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

from . import step_code
from .env import parse_env_file
from .settings import DEFAULT_ROUTER_BASE_URL, validate_router_base_url

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2

ROUTER_ENV_NAMES = (
    "STEP_PLAN_API_KEY",
    "STEP_PLAN_BASE_URL",
    "STEP_PLAN_PROTOCOL",
    "STEP5_MODEL_ID",
    "STEP37_FLASH_MODEL_ID",
)
BLOCKED_OPTIONS = {
    "--provider": "the provider is managed by Step Router",
    "--api-key": "credentials are managed by Step Router",
    "--models": "model cycling would bypass the Step Router provider",
    "--session-dir": "sessions are managed by Step Router",
    "--fork": "forking sessions is not supported by sr",
    "--session-file": "session files are managed by Step Router",
}
HELP_TEXT = """\
Step Router launcher (sr) - run the native Step Code CLI through Step Router

Usage:
  sr [options] [--] [@files...] [messages...]
  sr --model auto|step5|flash [options] [messages...]
  sr -c [options] [messages...]
  sr -r
  sr --session <id> [options] [messages...]
  sr doctor [--json]
  sr stop
  sr --help

Models:
  auto    automatic routing (default for new sessions)  -> step-router
  step5   fixed Step 5                                  -> step-5-explicit
  flash   fixed Step 3.7 Flash                          -> step-3.7-flash-explicit

Sessions:
  -c, --continue      resume the most recent Step Router session for this directory
  -r, --resume        open the native Step Code session selector
  --session <id>      resume a specific Step Router session (id or unique id prefix)
  -c and --session restore the saved router model unless --model is given.
  -r opens the native selector; it uses automatic routing unless --model is given.

Other options are passed through to the Step Code CLI (for example -p, --name,
--thinking, --approval-mode, --tools). Options that would bypass Step Router
(--provider, --api-key, --models, --session-dir, --fork) are rejected.

The Router listens on http://127.0.0.1:8899/v1 (Anthropic Messages profile),
starts automatically when needed, is shared between projects, and keeps
running after a session exits. Use `sr stop` to stop it.
"""


class UsageError(ValueError):
    """Raised for invalid launcher arguments."""


@dataclass
class LauncherOptions:
    command: str = "launch"
    model: str | None = None
    continue_session: bool = False
    resume: bool = False
    session: str | None = None
    passthrough: list[str] = field(default_factory=list)
    json: bool = False


@dataclass
class Check:
    name: str
    status: str
    detail: str = ""

    def render(self) -> str:
        marker = {"ok": "[OK]", "warn": "[WARN]", "fail": "[FAIL]"}.get(self.status, "[--]")
        return f"{marker} {self.name}" + (f" - {self.detail}" if self.detail else "")


def map_model(value: str) -> str:
    normalized = value.strip().lower()
    if normalized in step_code.MODEL_ALIASES:
        return step_code.MODEL_ALIASES[normalized]
    raise UsageError(f"unknown --model value {value!r}; use auto, step5, or flash")


def validate_session_id(value: str) -> str:
    candidate = value.strip()
    if not candidate:
        raise UsageError("--session requires a non-empty session id")
    if any(separator in candidate for separator in ("/", "\\")) or candidate.endswith(".jsonl"):
        raise UsageError(
            "--session accepts a Step Router session id, not a file path; "
            "use `sr -c` or `sr --session <id>`"
        )
    if not step_code.SESSION_ID_PATTERN.fullmatch(candidate):
        raise UsageError(f"invalid session id {value!r}")
    return candidate


def parse_args(argv: Sequence[str]) -> LauncherOptions:
    args = list(argv)
    options = LauncherOptions()
    if args[:1] == ["doctor"]:
        options.command = "doctor"
        for arg in args[1:]:
            if arg == "--json":
                options.json = True
            elif arg in ("-h", "--help"):
                options.command = "help"
            else:
                raise UsageError(f"unknown option for `sr doctor`: {arg}")
        return options
    if args[:1] == ["stop"]:
        options.command = "stop"
        for arg in args[1:]:
            if arg in ("-h", "--help"):
                options.command = "help"
            else:
                raise UsageError(f"unknown option for `sr stop`: {arg}")
        return options

    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--":
            options.passthrough.extend(args[index:])
            break
        if arg in ("-h", "--help"):
            options.command = "help"
            return options
        if arg == "--model":
            if index + 1 >= len(args):
                raise UsageError("--model requires a value: auto, step5, or flash")
            options.model = map_model(args[index + 1])
            index += 2
            continue
        if arg.startswith("--model="):
            options.model = map_model(arg.split("=", 1)[1])
            index += 1
            continue
        if arg in ("-c", "--continue"):
            options.continue_session = True
            index += 1
            continue
        if arg in ("-r", "--resume"):
            if index + 1 < len(args) and not args[index + 1].startswith("-"):
                raise UsageError(
                    "`-r` opens the session selector and does not take a session id or message; "
                    "use `sr --session <id>` to resume a specific session"
                )
            options.resume = True
            index += 1
            continue
        if arg.startswith("--resume="):
            raise UsageError(
                "`--resume=<value>` is not supported by sr; use `sr --session <id>` or bare `-r`"
            )
        if arg == "--session":
            if index + 1 >= len(args):
                raise UsageError("--session requires a session id")
            options.session = validate_session_id(args[index + 1])
            index += 2
            continue
        if arg.startswith("--session="):
            options.session = validate_session_id(arg.split("=", 1)[1])
            index += 1
            continue
        name = arg.split("=", 1)[0]
        if name in BLOCKED_OPTIONS:
            raise UsageError(f"{name} is not supported by sr: {BLOCKED_OPTIONS[name]}")
        options.passthrough.append(arg)
        index += 1
    selectors = sum([options.continue_session, options.resume, options.session is not None])
    if selectors > 1:
        raise UsageError("use only one of -c/--continue, -r/--resume, or --session <id>")
    return options


def resolve_endpoint(env: Mapping[str, str]) -> tuple[str, bool]:
    override = env.get(step_code.ENDPOINT_ENV, "").strip()
    if not override:
        return DEFAULT_ROUTER_BASE_URL, False
    return validate_router_base_url(override), True


ENV_FILES_DISABLED_ENV = "STEP_ROUTER_DISABLE_ENV_FILES"


def env_files_enabled(env: Mapping[str, str]) -> bool:
    value = env.get(ENV_FILES_DISABLED_ENV, "").strip().lower()
    return value not in {"1", "true", "yes", "on"}


def router_environment(
    base_env: Mapping[str, str],
    product_root: Path,
    *,
    read_env_files: bool = True,
) -> dict[str, str]:
    """Resolve router settings from process env > product .env > repository .env.

    ``read_env_files=False`` (or ``STEP_ROUTER_DISABLE_ENV_FILES=1`` in the
    launcher environment) disables both .env fallbacks for fully controlled
    runs such as acceptance tests.
    """
    env = {name: base_env[name] for name in ROUTER_ENV_NAMES if base_env.get(name, "").strip()}
    if read_env_files and any(not env.get(name, "").strip() for name in ROUTER_ENV_NAMES):
        product_env = parse_env_file(product_root / ".env")
        repo_env = parse_env_file(step_code.ROOT / ".env")
        for source in (product_env, repo_env):
            for name in ROUTER_ENV_NAMES:
                if name == "STEP_PLAN_API_KEY":
                    continue
                if not env.get(name, "").strip() and source.get(name, "").strip():
                    env[name] = source[name]
        key = env.get("STEP_PLAN_API_KEY", "").strip()
        for source in (product_env, repo_env):
            if not key:
                key = source.get("STEP_PLAN_API_KEY", "").strip()
        env["STEP_PLAN_API_KEY"] = key
    else:
        env["STEP_PLAN_API_KEY"] = env.get("STEP_PLAN_API_KEY", "").strip()
    return env


def run_launch(options: LauncherOptions, base_env: Mapping[str, str]) -> int:
    cwd = Path.cwd()
    root = step_code.resolve_product_root(base_env)
    paths = step_code.product_paths(root)
    try:
        endpoint, override = resolve_endpoint(base_env)
    except ValueError as exc:
        print(f"sr: {exc}", file=sys.stderr)
        return EXIT_USAGE
    cli = step_code.find_step_cli(base_env)
    if not cli:
        print(
            "sr: Step Code CLI (`step`) was not found. Install Step Code or set "
            f"{step_code.STEP_CLI_ENV} to the CLI executable.",
            file=sys.stderr,
        )
        return EXIT_USAGE
    controlled_env = step_code.controlled_env_enabled(base_env)
    if controlled_env:
        supported, missing = step_code.verify_controlled_cli_support(cli, base_env)
        if not supported:
            if missing:
                print(
                    "sr: controlled environment requires Step Code CLI support for: "
                    + ", ".join(missing)
                    + "; refusing to launch without isolation",
                    file=sys.stderr,
                )
            else:
                print(
                    "sr: could not verify Step Code CLI support for the controlled environment; "
                    "refusing to launch without isolation",
                    file=sys.stderr,
                )
            return EXIT_ERROR
    try:
        step_code.ensure_config(paths, endpoint)
        router_env = router_environment(base_env, root, read_env_files=env_files_enabled(base_env))
    except (step_code.ConfigError, ValueError) as exc:
        print(f"sr: {exc}", file=sys.stderr)
        return EXIT_USAGE

    session_dir = step_code.ensure_project_session_dir(paths, cwd)
    restore_ref = None
    session_argument = options.session
    if options.session is not None:
        match, ambiguous = step_code.find_project_session(paths, cwd, options.session)
        if ambiguous:
            print(
                f"sr: session id {options.session!r} is ambiguous; matches: "
                + ", ".join(ref.session_id for ref in ambiguous),
                file=sys.stderr,
            )
            return EXIT_USAGE
        if match is None:
            print(
                f"sr: no Step Router session matching {options.session!r} in this project",
                file=sys.stderr,
            )
            return EXIT_USAGE
        restore_ref = match
        session_argument = match.session_id
    elif options.continue_session:
        restore_ref = step_code.latest_project_session(paths, cwd)

    from . import service

    try:
        service.ensure_service(
            router_env,
            paths,
            endpoint_override=endpoint if override else None,
            on_progress=lambda message: print(f"sr: {message}", file=sys.stderr),
        )
    except ValueError as exc:
        print(f"sr: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except service.ServiceError as exc:
        print(f"sr: {exc}", file=sys.stderr)
        return exc.code

    if restore_ref is not None and not step_code.session_ref_is_current(restore_ref):
        print(
            f"sr: selected session {restore_ref.session_id!r} disappeared before launch; "
            "refusing to switch to another session",
            file=sys.stderr,
        )
        return EXIT_ERROR

    cli_env = step_code.build_cli_env(
        base_env, paths, session_dir=session_dir, controlled_env=controlled_env,
    )
    restore_choice = None
    if restore_ref is not None:
        restore_choice = step_code.resolve_restore_model(
            paths, cwd, router_env=router_env, session_ref=restore_ref,
        )
    effective_restore_model = restore_choice.model if restore_choice is not None else None
    unknown_saved_model = (
        restore_choice is not None
        and restore_choice.model is None
        and restore_choice.saved is not None
    )
    if unknown_saved_model:
        effective_restore_model = step_code.AUTO_MODEL
    model = options.model
    if model is None and restore_choice is not None:
        model = effective_restore_model
        if unknown_saved_model:
            print(
                f"sr: saved model {restore_choice.saved!r} is not a Step Router model; "
                "continuing with automatic routing",
                file=sys.stderr,
            )
    cli_args = step_code.build_cli_args(
        model=model,
        continue_session=options.continue_session and restore_ref is None,
        resume=options.resume,
        session=restore_ref.session_id if restore_ref is not None else session_argument,
        passthrough=options.passthrough,
        controlled_env=controlled_env,
    )
    start_size = None
    if restore_ref is not None:
        try:
            start_size = restore_ref.path.stat().st_size
        except OSError:
            print(
                f"sr: selected session {restore_ref.session_id!r} disappeared before launch; "
                "refusing to switch to another session",
                file=sys.stderr,
            )
            return EXIT_ERROR
    recovery_recorded_at = None
    if options.model is not None and restore_ref is not None:
        recovery_recorded_at = int(time.time() * 1000)
        try:
            step_code.record_session_recovery_guard(
                paths, cwd, restore_ref.session_id,
                model_change_id=step_code.session_model_change_id(restore_ref.path),
                previous_resolved_model=effective_restore_model,
                requested_model=options.model,
                recorded_at=recovery_recorded_at,
            )
        except OSError as exc:
            print(f"sr: cannot protect session model recovery: {exc}", file=sys.stderr)
            return EXIT_ERROR
    try:
        code = step_code.run_step_cli(cli, cli_args, cli_env, cwd)
    except step_code.CliLaunchError as exc:
        print(f"sr: {exc}", file=sys.stderr)
        return EXIT_ERROR
    if code == 0 and options.model is not None and restore_ref is not None and start_size is not None:
        try:
            if step_code.session_completed_turn(restore_ref.path, start_size) and step_code.session_model_change_allows(
                restore_ref.path, start_size, options.model,
            ):
                step_code.record_session_preference(
                    paths, cwd, restore_ref.session_id, options.model,
                    recorded_at=int(time.time() * 1000),
                    recovery_recorded_at=recovery_recorded_at,
                )
        except OSError:
            pass
    return code if code >= 0 else 128 - code


def _image_tag() -> str:
    from . import router

    image = router.IMAGE
    return image.rsplit(":", 1)[-1] if ":" in image else image


def collect_diagnostics(base_env: Mapping[str, str]) -> tuple[list[Check], list[str]]:
    from . import router, service

    checks: list[Check] = []
    blockers: list[str] = []
    root = step_code.resolve_product_root(base_env)
    paths = step_code.product_paths(root)

    endpoint, override = DEFAULT_ROUTER_BASE_URL, False
    try:
        endpoint, override = resolve_endpoint(base_env)
    except ValueError as exc:
        checks.append(Check("Launcher endpoint override", "fail", str(exc)))
        blockers.append("STEP_ROUTER_CODE_ENDPOINT is invalid")

    cli = step_code.find_step_cli(base_env)
    if cli:
        version = step_code.cli_version(cli, base_env)
        detail = cli + (f" (version {version})" if version else "")
        checks.append(Check("Step Code CLI detected", "ok", detail))
        if step_code.controlled_env_enabled(base_env):
            supported, missing = step_code.verify_controlled_cli_support(cli, base_env)
            if supported:
                checks.append(Check(
                    "Controlled CLI isolation support", "ok", "required isolation flags supported",
                ))
            elif missing:
                checks.append(Check(
                    "Controlled CLI isolation support", "fail", "missing: " + ", ".join(missing),
                ))
                blockers.append("Step Code CLI lacks controlled isolation flags: " + ", ".join(missing))
            else:
                checks.append(Check(
                    "Controlled CLI isolation support", "fail", "could not verify CLI --help support",
                ))
                blockers.append("Step Code CLI controlled isolation support could not be verified")
    else:
        checks.append(Check("Step Code CLI detected", "fail", "`step` was not found on PATH"))
        blockers.append("Step Code CLI is not available")

    status = step_code.config_status(paths, endpoint)
    if status.kind == "ok":
        checks.append(Check("Isolated configuration available", "ok", str(paths.config_path)))
    elif status.kind == "missing":
        checks.append(Check("Isolated configuration available", "missing", "created automatically on first `sr`"))
    elif status.kind == "outdated":
        checks.append(Check("Isolated configuration available", "warn", "updated automatically on next `sr`"))
    else:
        checks.append(Check("Isolated configuration available", "fail", status.message))
        blockers.append("isolated configuration is invalid")

    router_env: dict[str, str] = {}
    router_env_error: str | None = None
    try:
        router_env = router_environment(base_env, root, read_env_files=env_files_enabled(base_env))
    except ValueError as exc:
        router_env_error = str(exc)

    docker_version: str | None = None
    docker_error: str | None = None
    image_id: str | None = None
    image_error: str | None = None
    container_info = None
    container_error: str | None = None
    container_present = False

    if override:
        checks.append(Check("Docker daemon available", "skipped", "not used with a custom local endpoint"))
        checks.append(Check(f"Semantic Router {_image_tag()} image available", "skipped", "not used with a custom local endpoint"))
    else:
        try:
            docker_version = service.docker_server_version()
            checks.append(Check("Docker daemon available", "ok", f"server {docker_version}"))
        except service.ServiceError as exc:
            docker_error = str(exc)
            checks.append(Check("Docker daemon available", "fail", docker_error))
            blockers.append("Docker daemon is not available")
        if docker_version is not None:
            try:
                image_id = service.local_image_id()
            except service.ServiceError as exc:
                image_error = str(exc)
            if image_id:
                checks.append(Check(f"Semantic Router {_image_tag()} image available", "ok", image_id[:19]))
            elif image_error:
                checks.append(Check(f"Semantic Router {_image_tag()} image available", "fail", image_error))
                blockers.append("Semantic Router image cannot be inspected")
            else:
                checks.append(Check(
                    f"Semantic Router {_image_tag()} image available", "fail",
                    f"not found locally; pull it with `docker pull {router.IMAGE}`",
                ))
                blockers.append("Semantic Router image is not available locally")
        else:
            checks.append(Check(f"Semantic Router {_image_tag()} image available", "skipped", "Docker daemon unavailable"))

    if router_env_error:
        checks.append(Check("Step Plan credential configured", "fail", router_env_error))
        blockers.append("router configuration is invalid")
    elif router_env.get("STEP_PLAN_API_KEY", "").strip():
        checks.append(Check("Step Plan credential configured", "ok", "value hidden"))
    else:
        checks.append(Check(
            "Step Plan credential configured", "missing",
            "set STEP_PLAN_API_KEY or run scripts/init_sr_credentials.ps1",
        ))

    if not override and docker_version is not None:
        try:
            inspection = service.inspect_container(service.CONTAINER)
        except service.ServiceError as exc:
            container_error = str(exc)
            checks.append(Check("Router container running", "fail", container_error))
            blockers.append("Router container cannot be inspected")
        else:
            if inspection is None:
                checks.append(Check("Router container running", "missing", "not running; `sr` starts it automatically"))
            else:
                container_present = True
                try:
                    container_info = service.validate_container(inspection, service.CONTAINER)
                except service.ServiceError as exc:
                    container_error = str(exc)
                    checks.append(Check("Router container running", "fail", container_error))
                    blockers.append("Router container ownership check failed")
                else:
                    if container_info.running:
                        checks.append(Check("Router container running", "ok", container_info.container_id[:12]))
                    else:
                        checks.append(Check(
                            "Router container running", "fail",
                            "container exists but is stopped; run `sr stop` and then `sr`",
                        ))
                        blockers.append("Router container is stopped")
    elif not override:
        checks.append(Check("Router container running", "skipped", "Docker daemon unavailable"))
    else:
        checks.append(Check("Router container running", "skipped", "custom local endpoint"))

    if override:
        checks.append(Check("Messages profile active", "skipped", "custom local endpoint"))
    elif container_info is not None and container_info.running:
        checks.append(Check("Messages profile active", "ok", "profile=messages"))
    else:
        checks.append(Check("Messages profile active", "skipped", "router container not running"))

    if not override and container_info is not None and container_info.running:
        if image_id is not None and container_info.image_id != image_id:
            checks.append(Check(
                "Running configuration matches current settings", "fail",
                "container image differs from the local image; run `sr stop` and then `sr`",
            ))
            blockers.append("Router container image does not match the local image")
        elif router_env_error is None:
            try:
                fingerprint = service.config_fingerprint(router_env, allow_local_mock_without_key=True)
            except ValueError as exc:
                checks.append(Check("Running configuration matches current settings", "fail", str(exc)))
                blockers.append("Router configuration cannot be rendered")
            else:
                if container_info.fingerprint == fingerprint:
                    checks.append(Check("Running configuration matches current settings", "ok", fingerprint[:12]))
                else:
                    checks.append(Check(
                        "Running configuration matches current settings", "fail",
                        "container was started with different settings; run `sr stop` and then `sr`",
                    ))
                    blockers.append("Router container uses an older configuration")

    endpoint_ok = False
    models: set[str] = set()
    ok, value = service.fetch_models(endpoint, timeout=3.0)
    if ok:
        endpoint_ok = True
        models = value
    if override:
        if endpoint_ok:
            checks.append(Check("Local HTTP endpoint ready", "ok", endpoint))
        else:
            checks.append(Check("Local HTTP endpoint ready", "fail", f"{endpoint}: {value}"))
            blockers.append("custom router endpoint is not ready")
    elif container_info is not None and container_info.running:
        if endpoint_ok:
            checks.append(Check("Local HTTP endpoint ready", "ok", endpoint))
        else:
            checks.append(Check("Local HTTP endpoint ready", "fail", f"{endpoint}: {value}"))
            blockers.append("local HTTP endpoint is not ready")
    elif container_info is None and docker_version is not None:
        if endpoint_ok:
            checks.append(Check(
                "Local HTTP endpoint ready", "warn",
                f"{endpoint} is already served by an unmanaged service; stop it before starting sr",
            ))
            blockers.append("port 8899 is already in use by an unmanaged service")
        else:
            checks.append(Check("Local HTTP endpoint ready", "missing", "router not running"))
    else:
        checks.append(Check("Local HTTP endpoint ready", "skipped", "router container not running"))

    if endpoint_ok:
        missing = service.missing_models(models)
        if missing:
            checks.append(Check("Required model aliases available", "fail", "missing: " + ", ".join(missing)))
            blockers.append("required model aliases are missing")
        else:
            checks.append(Check(
                "Required model aliases available", "ok",
                ", ".join(step_code.REQUIRED_MODELS),
            ))
    else:
        checks.append(Check("Required model aliases available", "skipped", "local HTTP endpoint not ready"))

    if not override and container_info is None and docker_version is not None:
        if not service.port_available(service.HOST_PORT):
            checks.append(Check("Local port 8899", "fail", "already in use by another service"))
            blockers.append("port 8899 is already in use")
        else:
            checks.append(Check("Local port 8899", "ok", "available for automatic startup"))
    if (
        not override
        and container_info is None
        and docker_version is not None
        and not router_env.get("STEP_PLAN_API_KEY", "").strip()
        and router_env_error is None
    ):
        blockers.append("Step Plan credential is not configured")

    checks.append(Check("Live Step Plan connectivity not checked", "skipped", "no model requests are sent"))
    return checks, blockers


def run_doctor(base_env: Mapping[str, str], json_output: bool) -> int:
    checks, blockers = collect_diagnostics(base_env)
    ready = not blockers
    if json_output:
        print(json.dumps({
            "ready": ready,
            "checks": [{"name": check.name, "status": check.status, "detail": check.detail} for check in checks],
            "blockers": blockers,
        }, ensure_ascii=False, indent=2))
        return EXIT_OK if ready else EXIT_ERROR
    print("Step Router Doctor")
    print()
    for check in checks:
        print(check.render())
    print()
    if ready:
        print("Ready to launch Step Code.")
        return EXIT_OK
    print("Not ready to launch Step Code: " + "; ".join(dict.fromkeys(blockers)) + ".")
    return EXIT_ERROR


def run_stop(base_env: Mapping[str, str] | None = None) -> int:
    from . import service

    env = dict(os.environ) if base_env is None else base_env
    try:
        endpoint, override = resolve_endpoint(env)
    except ValueError as exc:
        print(f"sr: {exc}", file=sys.stderr)
        return EXIT_USAGE
    return service.stop_service(endpoint_override=endpoint if override else None)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        options = parse_args(args)
    except UsageError as exc:
        print(f"sr: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if options.command == "help":
        print(HELP_TEXT, end="")
        return EXIT_OK
    if options.command == "doctor":
        return run_doctor(dict(os.environ), options.json)
    if options.command == "stop":
        return run_stop(dict(os.environ))
    return run_launch(options, dict(os.environ))
