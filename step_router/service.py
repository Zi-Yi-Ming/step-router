"""Step Router service lifecycle for the ``sr`` Step Code launcher.

The launcher keeps one long-lived Messages-profile container
(``step-router-messages``) that is shared by every project and terminal. This
module reuses the Docker inspection, rendering, and ownership checks from
``step_router.router`` and adds HTTP readiness, reuse validation, attempt-bound
cleanup, and cross-process coordination.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import socket
import sys
import tempfile
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Mapping
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

from . import router
from .step_code import ProductPaths, REQUIRED_MODELS, file_lock, is_cli_env_name


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401 - stdlib signature
        return None


# Loopback readiness and doctor checks must never traverse an inherited HTTP
# proxy or follow a redirect away from the loopback endpoint.
_LOOPBACK_OPENER = build_opener(ProxyHandler({}), _NoRedirect())

CONTAINER = "step-router-messages"
OWNER_LABEL = router.OWNER_LABEL
OWNER_VALUE = router.OWNER_VALUE
PROFILE_LABEL = "step_router.profile"
PROFILE_VALUE = "messages"
PURPOSE_LABEL = "step_router.purpose"
PURPOSE_VALUE = "step-code"
CONFIG_LABEL = "step_router.config_sha256"
ATTEMPT_LABEL = "step_router.attempt"
HOST_PORT = 8899
BASE_URL = "http://127.0.0.1:8899/v1"
READY_TIMEOUT = 90.0
READY_POLL = 0.5
DOCKER_TIMEOUT = 30.0
DOCKER_START_TIMEOUT = 180.0
DOCKER_STOP_TIMEOUT = 60.0
ATTEMPT_CLEANUP_RECHECKS = 3
ATTEMPT_CLEANUP_RECHECK_DELAY = 0.2
_FULL_ID = re.compile(r"[0-9a-f]{64}")


class ServiceError(RuntimeError):
    def __init__(self, message: str, code: int = 1):
        super().__init__(message)
        self.code = code


class CleanupStatus(str, Enum):
    REMOVED = "removed"
    NOT_FOUND = "not found"
    FAILED = "failed"
    UNCONFIRMED = "unconfirmed"


@dataclass(frozen=True)
class CleanupResult:
    status: CleanupStatus
    detail: str = ""

    def __bool__(self) -> bool:
        return self.status in {CleanupStatus.REMOVED, CleanupStatus.NOT_FOUND}

    def summary(self) -> str:
        return f"cleanup: {self.status.value}" + (f" ({self.detail})" if self.detail else "")


@dataclass(frozen=True)
class ContainerInfo:
    container_id: str
    running: bool
    image_id: str
    fingerprint: str | None
    attempt: str | None = None


@dataclass(frozen=True)
class ServiceEndpoint:
    base_url: str
    container_id: str | None


def base_url_for_port(host_port: int) -> str:
    return f"http://127.0.0.1:{host_port}/v1"


def _docker_base_env() -> dict[str, str]:
    """Environment for Docker CLI subprocesses without Step/StepCode variables."""
    return {key: value for key, value in os.environ.items() if not is_cli_env_name(key)}


def _run(args: list[str], env: Mapping[str, str] | None = None, timeout: float = DOCKER_TIMEOUT):
    return router._run_docker(args, env=env, base_env=_docker_base_env(), timeout=timeout)


def _bindings_match(bindings: object, host_port: int, *, allow_declared: bool = False) -> bool:
    if not isinstance(bindings, dict) or "8899/tcp" not in bindings:
        return False
    if not allow_declared and set(bindings) != {"8899/tcp"}:
        return False
    if any(value is not None for key, value in bindings.items() if key != "8899/tcp"):
        return False
    entries = bindings.get("8899/tcp")
    if not isinstance(entries, list) or len(entries) != 1 or not isinstance(entries[0], dict):
        return False
    entry = entries[0]
    return entry.get("HostIp") == "127.0.0.1" and entry.get("HostPort") == str(host_port)


def _port_mapping_matches(inspection: dict, host_port: int, *, running: bool) -> bool:
    host_config = inspection.get("HostConfig")
    host_bindings = host_config.get("PortBindings") if isinstance(host_config, dict) else None
    network = inspection.get("NetworkSettings")
    network_ports = network.get("Ports") if isinstance(network, dict) else None
    if not isinstance(host_bindings, dict):
        return False
    if not _bindings_match(host_bindings, host_port):
        return False
    if running:
        if not isinstance(network, dict) or not isinstance(network_ports, dict) or not network_ports:
            return False
        if not _bindings_match(network_ports, host_port, allow_declared=True):
            return False
    return True


def inspect_container(container_name: str) -> dict | None:
    try:
        result = _run(["docker", "inspect", container_name])
    except router._DockerError as exc:
        raise ServiceError(str(exc), exc.returncode) from exc
    if result.returncode == 0:
        try:
            return router._parse_inspection(result, container_name)
        except router._DockerError as exc:
            raise ServiceError(str(exc), exc.returncode) from exc
    if router._docker_failure_kind(result) == "missing":
        return None
    error = router._docker_error(result, f"inspect container {container_name}", container_name)
    raise ServiceError(str(error), error.returncode)


def validate_container(
    inspection: dict,
    container_name: str,
    host_port: int = HOST_PORT,
    *,
    expected_id: str | None = None,
    expected_attempt: str | None = None,
    require_name: bool = True,
) -> ContainerInfo:
    if require_name:
        try:
            container_id = router._validated_container_id(inspection, container_name, OWNER_LABEL, OWNER_VALUE)
        except router._DockerError as exc:
            raise ServiceError(str(exc), 1) from exc
    else:
        container_id = inspection.get("Id")
        config = inspection.get("Config")
        labels = config.get("Labels") if isinstance(config, dict) else None
        labels = labels if isinstance(labels, dict) else {}
        if labels.get(OWNER_LABEL) != OWNER_VALUE:
            raise ServiceError(f"container {container_name} does not carry the Step Router owner label", 1)
        image = config.get("Image") if isinstance(config, dict) else None
        if image != router.IMAGE:
            raise ServiceError(
                f"container {container_name} image {image!r} does not match expected image {router.IMAGE!r}", 1,
            )
        if not isinstance(container_id, str) or not _FULL_ID.fullmatch(container_id):
            raise ServiceError(f"Docker inspect did not return a full container ID for {container_name}", 1)
    config = inspection.get("Config")
    labels = config.get("Labels") if isinstance(config, dict) else None
    labels = labels if isinstance(labels, dict) else {}
    if expected_id is not None and container_id != expected_id:
        raise ServiceError(f"container {container_name} ID changed; refusing to modify it", 1)
    if labels.get(PURPOSE_LABEL) != PURPOSE_VALUE:
        raise ServiceError(
            f"container {container_name} was not created by the Step Router launcher; refusing to modify it", 1,
        )
    if labels.get(PROFILE_LABEL) != PROFILE_VALUE:
        raise ServiceError(
            f"container {container_name} is not the Step Router Messages profile; refusing to modify it", 1,
        )
    attempt = labels.get(ATTEMPT_LABEL)
    if expected_attempt is not None and attempt != expected_attempt:
        raise ServiceError(
            f"container {container_name} does not belong to this startup attempt; refusing to modify it", 1,
        )
    state = inspection.get("State")
    status = state.get("Status") if isinstance(state, dict) else None
    if not _port_mapping_matches(inspection, host_port, running=status == "running"):
        raise ServiceError(
            f"container {container_name} does not map 127.0.0.1:{host_port} to the router listener; "
            "refusing to modify it", 1,
        )
    image_id = inspection.get("Image")
    if not isinstance(image_id, str) or not image_id.startswith("sha256:"):
        raise ServiceError(f"container {container_name} did not report a valid image ID", 1)
    fingerprint = labels.get(CONFIG_LABEL)
    return ContainerInfo(
        container_id=container_id,
        running=status == "running",
        image_id=image_id,
        fingerprint=fingerprint if isinstance(fingerprint, str) else None,
        attempt=attempt if isinstance(attempt, str) else None,
    )


def docker_server_version() -> str:
    try:
        result = _run(["docker", "info", "--format", "{{.ServerVersion}}"])
    except router._DockerError as exc:
        raise ServiceError(str(exc), exc.returncode) from exc
    if result.returncode != 0:
        error = router._docker_error(result, "query the Docker daemon")
        raise ServiceError(str(error), error.returncode)
    return result.stdout.strip()


def local_image_id() -> str | None:
    try:
        result = _run(["docker", "image", "inspect", router.IMAGE, "--format", "{{.Id}}"])
    except router._DockerError as exc:
        raise ServiceError(str(exc), exc.returncode) from exc
    if result.returncode == 0:
        value = result.stdout.strip()
        return value or None
    text = f"{result.stderr}\n{result.stdout}".lower()
    if router._docker_failure_kind(result) == "missing" or "no such image" in text:
        return None
    error = router._docker_error(result, f"inspect image {router.IMAGE}")
    raise ServiceError(str(error), error.returncode)


def config_fingerprint(
    env: Mapping[str, str],
    template_path: Path | None = None,
    *,
    allow_local_mock_without_key: bool = False,
) -> str:
    with tempfile.TemporaryDirectory(prefix="step-router-fingerprint-") as tmp:
        rendered = router.render_config(
            template_path or router.ROOT / "config" / "router.yaml",
            Path(tmp) / "router.runtime.yaml",
            env,
            profile="messages",
            allow_local_mock_without_key=allow_local_mock_without_key,
        )
        return hashlib.sha256(rendered.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def fetch_models(base_url: str, timeout: float = 3.0) -> tuple[bool, object]:
    url = base_url.rstrip("/") + "/models"
    try:
        with _LOOPBACK_OPENER.open(url, timeout=timeout) as response:
            if response.status != 200:
                return False, f"HTTP {response.status}"
            payload = json.load(response)
    except HTTPError as exc:
        return False, f"HTTP {exc.code}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        return False, "unexpected /v1/models response"
    models = {
        item.get("id") for item in data
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    }
    return True, models


def missing_models(models: set[str]) -> list[str]:
    return [name for name in REQUIRED_MODELS if name not in models]


def wait_for_models(
    base_url: str,
    timeout: float,
    poll: float = READY_POLL,
    required: tuple[str, ...] = REQUIRED_MODELS,
) -> tuple[bool, str]:
    deadline = time.monotonic() + timeout
    last = "no response"
    while True:
        ok, value = fetch_models(base_url)
        if ok:
            missing = [name for name in required if name not in value]
            if not missing:
                return True, "ready"
            last = "missing model aliases: " + ", ".join(missing)
        else:
            last = str(value)
        if time.monotonic() >= deadline:
            return False, last
        time.sleep(poll)


def _stop_and_remove(container_id: str, container_name: str) -> None:
    router._stop_and_remove_container(
        container_id, container_name, base_env=_docker_base_env(), timeout=DOCKER_STOP_TIMEOUT,
    )


def _report_cleanup_problem(context: str, result: CleanupResult) -> None:
    if result.status in {CleanupStatus.FAILED, CleanupStatus.UNCONFIRMED}:
        print(f"sr: {context}: {result.summary()}", file=sys.stderr)


def _cleanup_known_container(
    container_id: str,
    attempt: str,
    container_name: str,
    host_port: int,
    *,
    context: str,
) -> CleanupResult:
    try:
        inspection = inspect_container(container_id)
    except ServiceError as exc:
        return CleanupResult(CleanupStatus.UNCONFIRMED, str(exc))
    except router._DockerError as exc:
        if exc.kind == "missing":
            return CleanupResult(CleanupStatus.NOT_FOUND)
        return CleanupResult(CleanupStatus.UNCONFIRMED, str(exc))
    if inspection is None:
        return CleanupResult(CleanupStatus.NOT_FOUND)
    try:
        info = validate_container(
            inspection, container_name, host_port=host_port,
            expected_id=container_id, expected_attempt=attempt, require_name=False,
        )
    except ServiceError as exc:
        return CleanupResult(CleanupStatus.UNCONFIRMED, str(exc))
    try:
        _stop_and_remove(info.container_id, container_name)
    except router._DockerError as exc:
        if exc.kind == "missing":
            return CleanupResult(CleanupStatus.NOT_FOUND)
        return CleanupResult(CleanupStatus.FAILED, str(exc))
    return CleanupResult(CleanupStatus.REMOVED)


def _remove_attempt_container(
    attempt: str,
    container_name: str,
    host_port: int,
    *,
    recheck: bool = False,
) -> CleanupResult:
    """Clean up a partial container only when it carries this attempt's label."""
    checks = ATTEMPT_CLEANUP_RECHECKS if recheck else 1
    for index in range(checks):
        try:
            result = _run([
                "docker", "ps", "-aq", "--no-trunc", "--filter", f"label={ATTEMPT_LABEL}={attempt}",
            ])
        except router._DockerError as exc:
            cleanup = CleanupResult(CleanupStatus.UNCONFIRMED, str(exc))
            _report_cleanup_problem("could not inspect startup attempt containers", cleanup)
            return cleanup
        if result.returncode != 0:
            cleanup = CleanupResult(CleanupStatus.UNCONFIRMED, "attempt query failed")
            _report_cleanup_problem("could not verify startup attempt containers", cleanup)
            return cleanup
        raw_ids = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if any(not _FULL_ID.fullmatch(value) for value in raw_ids):
            cleanup = CleanupResult(CleanupStatus.UNCONFIRMED, "attempt query returned an invalid container ID")
            _report_cleanup_problem("leaving startup attempt containers untouched", cleanup)
            return cleanup
        if not raw_ids:
            if index + 1 < checks:
                time.sleep(ATTEMPT_CLEANUP_RECHECK_DELAY)
                continue
            detail = "not found during bounded recheck" if recheck else "no matching container"
            return CleanupResult(CleanupStatus.NOT_FOUND, detail)
        if len(raw_ids) > 1:
            cleanup = CleanupResult(CleanupStatus.UNCONFIRMED, "multiple containers carry this startup attempt")
            _report_cleanup_problem("leaving startup attempt containers untouched", cleanup)
            return cleanup
        cleanup = _cleanup_known_container(
            raw_ids[0], attempt, container_name, host_port, context="startup attempt container",
        )
        _report_cleanup_problem("could not clean up startup attempt container", cleanup)
        return cleanup
    return CleanupResult(CleanupStatus.NOT_FOUND, "not found during bounded recheck")


def _remove_started_container(
    container_id: str,
    attempt: str,
    container_name: str,
    host_port: int,
) -> CleanupResult:
    """Clean up the exact container created by this attempt (never by name)."""
    cleanup = _cleanup_known_container(
        container_id, attempt, container_name, host_port, context="started container",
    )
    _report_cleanup_problem("could not clean up container", cleanup)
    return cleanup


def ensure_service(
    router_env: Mapping[str, str],
    paths: ProductPaths,
    *,
    endpoint_override: str | None = None,
    container_name: str = CONTAINER,
    host_port: int = HOST_PORT,
    ready_timeout: float = READY_TIMEOUT,
    on_progress: Callable[[str], None] | None = None,
) -> ServiceEndpoint:
    """Reuse a compatible running router or start the Messages-profile service."""
    notify = on_progress or (lambda _message: None)
    if endpoint_override is not None:
        base_url = endpoint_override.rstrip("/")
        ok, value = fetch_models(base_url, timeout=5.0)
        if not ok:
            raise ServiceError(f"custom router endpoint {base_url} is not ready: {value}", 1)
        missing = missing_models(value)
        if missing:
            raise ServiceError(f"custom router endpoint {base_url} is missing model aliases: {', '.join(missing)}", 1)
        return ServiceEndpoint(base_url, None)

    paths.runtime_root.mkdir(parents=True, exist_ok=True)
    with file_lock(paths.lock_path):
        base_url = base_url_for_port(host_port)
        inspection = inspect_container(container_name)
        if inspection is not None:
            info = validate_container(inspection, container_name, host_port=host_port)
            if not info.running:
                raise ServiceError(
                    f"container {container_name} exists but is not running; run `sr stop` and then `sr` again", 1,
                )
            image_id = local_image_id()
            if image_id is None:
                raise ServiceError(
                    f"image {router.IMAGE} is not available locally; pull it with `docker pull {router.IMAGE}`", 1,
                )
            if info.image_id != image_id:
                raise ServiceError(
                    f"container {container_name} uses image {info.image_id}, but the local {router.IMAGE} image is "
                    f"{image_id}; run `sr stop` and then `sr` again", 1,
                )
            fingerprint = config_fingerprint(router_env, allow_local_mock_without_key=True)
            if info.fingerprint != fingerprint:
                raise ServiceError(
                    f"container {container_name} was started with a different router configuration; "
                    "run `sr stop` and then `sr` again to apply the current settings", 1,
                )
            ok, reason = wait_for_models(base_url, min(ready_timeout, 10.0))
            if not ok:
                raise ServiceError(
                    f"container {container_name} is running but the local HTTP endpoint is not ready: {reason}", 1,
                )
            return ServiceEndpoint(base_url, info.container_id)

        api_key = router.resolve_api_key(router_env)
        if not api_key:
            raise ServiceError(
                "STEP_PLAN_API_KEY is not configured. Set it in the environment or run "
                "scripts/init_sr_credentials.ps1; run `sr doctor` for a full diagnosis.", 2,
            )
        image_id = local_image_id()
        if image_id is None:
            raise ServiceError(
                f"image {router.IMAGE} is not available locally; pull it manually with "
                f"`docker pull {router.IMAGE}` (sr never pulls images automatically)", 1,
            )
        if not port_available(host_port):
            raise ServiceError(
                f"port 127.0.0.1:{host_port} is already in use by another service (for example the "
                "OpenAI-profile `step-router` container). Stop that service "
                "(`python -m step_router router stop` for the manual router) and run `sr` again.", 1,
            )
        notify(f"starting Step Router ({router.IMAGE}) on {base_url} ...")
        rendered = router.render_config(
            router.ROOT / "config" / "router.yaml",
            paths.runtime_config_dir / "router.runtime.yaml",
            router_env,
            profile="messages",
        )
        fingerprint = hashlib.sha256(rendered.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
        attempt = secrets.token_hex(16)
        labels = {
            OWNER_LABEL: OWNER_VALUE,
            PURPOSE_LABEL: PURPOSE_VALUE,
            PROFILE_LABEL: PROFILE_VALUE,
            CONFIG_LABEL: fingerprint,
            ATTEMPT_LABEL: attempt,
        }
        command = router.build_docker_command(
            rendered, container_name, host_port=host_port, labels=labels, pull="never",
        )
        try:
            result = _run(command, env={"STEP_PLAN_API_KEY": api_key}, timeout=DOCKER_START_TIMEOUT)
        except KeyboardInterrupt:
            cleanup = _remove_attempt_container(attempt, container_name, host_port, recheck=True)
            raise ServiceError(
                f"interrupted while starting Step Router; {cleanup.summary()}", 130,
            )
        except router._DockerError as exc:
            cleanup = _remove_attempt_container(
                attempt, container_name, host_port, recheck=exc.kind == "timeout",
            )
            raise ServiceError(f"{exc}; {cleanup.summary()}", exc.returncode) from exc
        if result.returncode != 0:
            error = router._docker_error(result, f"start container {container_name}", container_name)
            cleanup = _remove_attempt_container(attempt, container_name, host_port)
            raise ServiceError(f"{error}; {cleanup.summary()}", error.returncode)
        started_id = result.stdout.strip()
        if not _FULL_ID.fullmatch(started_id):
            cleanup = _remove_attempt_container(attempt, container_name, host_port)
            raise ServiceError(
                f"docker run for {container_name} did not return a full container ID; {cleanup.summary()}", 1,
            )
        try:
            ok, reason = wait_for_models(base_url, ready_timeout)
            if not ok:
                raise ServiceError(
                    f"Step Router did not become ready at {base_url} within {ready_timeout:.0f}s: {reason}", 1,
                )
            after = inspect_container(started_id)
            if after is None:
                raise ServiceError(f"container {started_id[:12]} disappeared after startup", 1)
            info = validate_container(
                after, container_name, host_port=host_port,
                expected_id=started_id, expected_attempt=attempt,
            )
            if not info.running or info.fingerprint != fingerprint or info.image_id != image_id:
                raise ServiceError(f"container {container_name} did not report the expected configuration after startup", 1)
        except KeyboardInterrupt:
            cleanup = _remove_started_container(started_id, attempt, container_name, host_port)
            raise ServiceError(
                f"interrupted while starting Step Router; {cleanup.summary()}", 130,
            )
        except BaseException:
            cleanup = _remove_started_container(started_id, attempt, container_name, host_port)
            _report_cleanup_problem("could not clean up container after startup failure", cleanup)
            raise
        return ServiceEndpoint(base_url, info.container_id)


def stop_service(
    container_name: str = CONTAINER,
    host_port: int = HOST_PORT,
    *,
    endpoint_override: str | None = None,
) -> int:
    if endpoint_override is not None:
        print(
            f"custom endpoint {endpoint_override} is configured; "
            "sr does not manage a router container in this mode"
        )
        return 0
    try:
        inspection = inspect_container(container_name)
        if inspection is None:
            print(f"no Step Router service container named {container_name}; nothing to stop")
            return 0
        info = validate_container(inspection, container_name, host_port=host_port)
        _stop_and_remove(info.container_id, container_name)
    except ServiceError as exc:
        print(str(exc), file=sys.stderr)
        return exc.code
    except router._DockerError as exc:
        print(str(exc), file=sys.stderr)
        return exc.returncode
    print(f"stopped {container_name}")
    return 0
