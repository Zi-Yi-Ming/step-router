from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit

from .env import load_project_env
from .settings import DEFAULT_STEP_PLAN_BASE_URL, native_model_id, resolve_api_key, step_plan_base_url

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "ghcr.io/vllm-project/semantic-router/vllm-sr:v0.5.0"
CONTAINER = "step-router"
OWNER_LABEL = "step_router.owner"
OWNER_VALUE = "step-router"
PLACEHOLDERS = (
    "__STEP_PLAN_BASE_URL__", "__STEP5_MODEL_ID__", "__STEP37_FLASH_MODEL_ID__", "__STEP_PLAN_PROTOCOL__",
    "__ROUTER_API_FORMAT__", "__ROUTER_BACKEND_PROVIDER__", "__ROUTER_LISTENER_APIS__", "__ROUTER_AUTH_EXTRA__",
)
PROFILES = {
    "openai": {
        "api_format": "openai",
        "provider": "openai-compatible",
        "listener_apis": "",
        "auth_extra": "",
    },
    "messages": {
        "api_format": "messages",
        "provider": "anthropic-compatible",
        "listener_apis": "apis:\n      messages: {}",
        "auth_extra": 'header: x-api-key\n            prefix: ""',
    },
}
POLICIES = ("baseline", "lightweight-dev")
POLICY_DIR = ROOT / "config" / "policies"
VALIDATION_DOCKER_ENV = (
    "STEP_PLAN_BASE_URL",
    "STEP5_MODEL_ID",
    "STEP37_FLASH_MODEL_ID",
    "STEP_PLAN_API_KEY",
    "STEP_PLAN_PROTOCOL",
    "PYTHONIOENCODING",
)


def _construct_unique_mapping(loader, node, deep: bool = False) -> dict:
    loader.flatten_mapping(node)
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in mapping
        except TypeError as exc:
            raise ValueError("router config contains an unhashable mapping key") from exc
        if duplicate:
            raise ValueError("router config contains a duplicate YAML key")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


def _load_router_config(text: str) -> dict:
    # Keep offline commands that do not render router config standard-library only.
    import yaml

    class UniqueKeyLoader(yaml.SafeLoader):
        pass

    UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping)
    try:
        config = yaml.load(text, Loader=UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise ValueError("router config is not valid YAML") from exc
    if not isinstance(config, dict):
        raise ValueError("router config must be a mapping")
    return config


def _provider_models(config: dict) -> list[dict]:
    providers = config.get("providers")
    if not isinstance(providers, dict):
        raise ValueError("router config providers must be a mapping")
    models = providers.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("router config providers.models must be a non-empty list")
    if any(not isinstance(model, dict) for model in models):
        raise ValueError("router config providers.models entries must be mappings")
    return models


def resolve_profile(profile: str) -> dict:
    try:
        return PROFILES[profile]
    except KeyError as exc:
        raise ValueError(f"unknown router profile {profile!r}; choose openai or messages") from exc


def resolve_policy(policy: str) -> Path | None:
    if policy not in POLICIES:
        raise ValueError(f"unknown routing policy {policy!r}; choose " + " or ".join(POLICIES))
    if policy == "baseline":
        return None
    return POLICY_DIR / f"{policy}.yaml"


def _policy_keyword_names(recipe: dict) -> list[str]:
    signals = recipe.get("signals") or {}
    keywords = signals.get("keywords") or []
    return [rule.get("name") for rule in keywords if isinstance(rule, dict)]


def _validate_policy_conditions(recipe: dict, decision: dict) -> None:
    signals = recipe.get("signals") or {}
    declared = {
        "keyword": set(_policy_keyword_names(recipe)),
        "context": {rule.get("name") for rule in signals.get("context") or [] if isinstance(rule, dict)},
        "conversation": {rule.get("name") for rule in signals.get("conversation") or [] if isinstance(rule, dict)},
    }

    def walk(node: object) -> None:
        if not isinstance(node, dict):
            raise ValueError("policy decision rules must be mappings")
        if "type" in node:
            signal_type = node.get("type")
            if signal_type not in declared:
                raise ValueError(f"policy decision references unsupported signal type {signal_type!r}")
            if node.get("name") not in declared[signal_type]:
                raise ValueError(
                    f"policy decision {decision.get('name')!r} references undeclared "
                    f"{signal_type} signal {node.get('name')!r}"
                )
            return
        for condition in node.get("conditions") or []:
            walk(condition)

    walk(decision.get("rules"))


def _apply_policy(text: str, policy: str) -> str:
    overlay_path = resolve_policy(policy)
    if overlay_path is None:
        return text
    if not overlay_path.is_file():
        raise ValueError(f"routing policy overlay is missing: {overlay_path.name}")
    overlay = _load_router_config(overlay_path.read_text(encoding="utf-8"))
    if overlay.get("name") != policy:
        raise ValueError("routing policy overlay name does not match the requested policy")
    config = _load_router_config(text)
    recipes = config.get("recipes")
    if not isinstance(recipes, list):
        raise ValueError("router config recipes must be a list")
    recipe_name = overlay.get("recipe")
    recipe = next(
        (item for item in recipes if isinstance(item, dict) and item.get("name") == recipe_name),
        None,
    )
    if recipe is None:
        raise ValueError(f"routing policy recipe {recipe_name!r} was not found")
    signals = recipe.setdefault("signals", {})
    if not isinstance(signals, dict):
        raise ValueError("routing policy recipe signals must be a mapping")
    keywords = signals.setdefault("keywords", [])
    if not isinstance(keywords, list) or any(not isinstance(rule, dict) for rule in keywords):
        raise ValueError("routing policy recipe keywords must be a list of mappings")
    by_name = {rule.get("name"): rule for rule in keywords}

    extensions = overlay.get("extend_keyword_signals") or {}
    if not isinstance(extensions, dict):
        raise ValueError("extend_keyword_signals must be a mapping")
    for signal_name, extra_keywords in extensions.items():
        rule = by_name.get(signal_name)
        if rule is None:
            raise ValueError(f"cannot extend unknown keyword signal {signal_name!r}")
        if not isinstance(extra_keywords, list) or any(
            not isinstance(keyword, str) or not keyword.strip() for keyword in extra_keywords
        ):
            raise ValueError(f"keyword extensions for {signal_name!r} must be non-empty strings")
        existing = list(rule.get("keywords") or [])
        for keyword in extra_keywords:
            if keyword not in existing:
                existing.append(keyword)
        rule["keywords"] = existing

    added_signals = overlay.get("add_keyword_signals") or []
    if not isinstance(added_signals, list):
        raise ValueError("add_keyword_signals must be a list")
    for rule in added_signals:
        if not isinstance(rule, dict):
            raise ValueError("added keyword signals must be mappings")
        name = rule.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("added keyword signal requires a name")
        if name in by_name:
            raise ValueError(f"keyword signal {name!r} already exists in the recipe")
        if rule.get("operator") not in {"OR", "AND", "NOR"}:
            raise ValueError(f"keyword signal {name!r} has an unsupported operator")
        words = rule.get("keywords")
        if not isinstance(words, list) or not words or any(
            not isinstance(keyword, str) or not keyword.strip() for keyword in words
        ):
            raise ValueError(f"keyword signal {name!r} requires a non-empty keyword list")
        keywords.append(rule)
        by_name[name] = rule

    decisions = recipe.setdefault("decisions", [])
    if not isinstance(decisions, list) or any(not isinstance(item, dict) for item in decisions):
        raise ValueError("routing policy recipe decisions must be a list of mappings")
    decision_names = {item.get("name") for item in decisions}
    priorities = {item.get("priority") for item in decisions}
    added_decisions = overlay.get("add_decisions") or []
    if not isinstance(added_decisions, list):
        raise ValueError("add_decisions must be a list")
    for decision in added_decisions:
        if not isinstance(decision, dict):
            raise ValueError("added policy decisions must be mappings")
        name = decision.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("added policy decision requires a name")
        if name in decision_names:
            raise ValueError(f"decision {name!r} already exists in the recipe")
        priority = decision.get("priority")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise ValueError(f"decision {name!r} requires an integer priority")
        if priority in priorities:
            raise ValueError(f"decision {name!r} reuses existing priority {priority}")
        _validate_policy_conditions(recipe, decision)
        decisions.append(decision)
        decision_names.add(name)
        priorities.add(priority)

    return yaml_dump(config)


def yaml_dump(config: dict) -> str:
    import yaml

    return yaml.safe_dump(
        config, sort_keys=False, allow_unicode=True, default_flow_style=False, width=4096,
    )


def render_config(
    template_path: Path,
    output_path: Path,
    env: Mapping[str, str],
    profile: str = "openai",
    *,
    policy: str = "baseline",
    allow_local_mock_without_key: bool = False,
) -> Path:
    selected = resolve_profile(profile)
    resolve_policy(policy)
    base_url = step_plan_base_url(env, allow_local_mock_without_key=allow_local_mock_without_key)
    protocol = env.get("STEP_PLAN_PROTOCOL", urlsplit(base_url).scheme).strip() or urlsplit(base_url).scheme
    if protocol != urlsplit(base_url).scheme:
        raise ValueError("STEP_PLAN_PROTOCOL must match the endpoint scheme")
    text = template_path.read_text(encoding="utf-8")
    replacements = {
        "__STEP_PLAN_BASE_URL__": base_url,
        "__STEP5_MODEL_ID__": native_model_id(env, "step5"),
        "__STEP37_FLASH_MODEL_ID__": native_model_id(env, "step37-flash"),
        "__STEP_PLAN_PROTOCOL__": protocol,
        "__ROUTER_API_FORMAT__": selected["api_format"],
        "__ROUTER_BACKEND_PROVIDER__": selected["provider"],
        "__ROUTER_LISTENER_APIS__": selected["listener_apis"],
        "__ROUTER_AUTH_EXTRA__": selected["auth_extra"],
    }
    for placeholder, value in replacements.items():
        text = text.replace(placeholder, value)
    unresolved = [name for name in PLACEHOLDERS if name in text]
    if unresolved:
        raise ValueError("unresolved template placeholders: " + ", ".join(unresolved))
    text = _apply_policy(text, policy)
    if "STEP_PLAN_API_KEY" not in text:
        raise ValueError("template must keep the STEP_PLAN_API_KEY environment reference")
    _validate_model_identities(text)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        validate_rendered_backends(temporary, base_url)
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return output_path


def _validate_model_identities(text: str) -> None:
    config = _load_router_config(text)
    provider_model_ids = []
    for model in _provider_models(config):
        provider_model_id = model.get("provider_model_id")
        if not isinstance(provider_model_id, str) or not provider_model_id.strip():
            raise ValueError("provider_model_id must be a non-empty string")
        provider_model_ids.append(provider_model_id)
    if len(provider_model_ids) != len(set(provider_model_ids)):
        raise ValueError("logical models must use distinct provider_model_id values")

    entrypoints = config.get("entrypoints")
    if not isinstance(entrypoints, list):
        raise ValueError("entrypoints must be a list")
    entrypoint_model_names = []
    for entrypoint in entrypoints:
        if not isinstance(entrypoint, dict):
            raise ValueError("entrypoints entries must be mappings")
        model_names = entrypoint.get("model_names")
        if not isinstance(model_names, list) or not model_names or any(
            not isinstance(name, str) or not name.strip() for name in model_names
        ):
            raise ValueError("entrypoint model_names must be a list of non-empty strings")
        entrypoint_model_names.extend(model_names)
    conflicts = sorted(set(provider_model_ids).intersection(entrypoint_model_names))
    if conflicts:
        raise ValueError("provider_model_id must not match entrypoint model names: " + ", ".join(conflicts))


def validate_rendered_backends(config_path: Path, expected_base_url: str) -> None:
    config = _load_router_config(config_path.read_text(encoding="utf-8"))
    endpoints = []
    for model in _provider_models(config):
        backend_refs = model.get("backend_refs")
        if not isinstance(backend_refs, list) or not backend_refs:
            raise ValueError("providers.models backend_refs must be a non-empty list")
        for backend_ref in backend_refs:
            if not isinstance(backend_ref, dict):
                raise ValueError("providers.models backend_refs entries must be mappings")
            endpoint = backend_ref.get("endpoint")
            if not isinstance(endpoint, str) or not endpoint.strip():
                raise ValueError("backend endpoint must be a non-empty string")
            endpoints.append(endpoint)
    expected = expected_base_url.rstrip("/")
    if not endpoints:
        raise ValueError("rendered config has no inference backend endpoints")
    for endpoint in endpoints:
        try:
            parsed_endpoint = urlsplit(endpoint)
            valid = (
                parsed_endpoint.scheme in {"http", "https"}
                and bool(parsed_endpoint.hostname)
                and parsed_endpoint.username is None
                and parsed_endpoint.password is None
                and not parsed_endpoint.query
                and not parsed_endpoint.fragment
            )
            parsed_endpoint.port
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("rendered config contains invalid backend endpoints")
    mismatched = [endpoint for endpoint in endpoints if endpoint.rstrip("/") != expected]
    if mismatched:
        raise ValueError("rendered config contains unexpected backend endpoints")
    parsed = urlsplit(expected)
    if parsed.hostname in {"127.0.0.1", "localhost", "host.docker.internal"}:
        if parsed.scheme != "http" or parsed.path != "/step_plan/v1":
            raise ValueError("mock backend must use http and /step_plan/v1")


def build_docker_command(
    config_path: Path,
    container_name: str = CONTAINER,
    image: str = IMAGE,
    host_port: int = 8899,
    labels: Mapping[str, str] | None = None,
    pull: str | None = None,
) -> list[str]:
    command = ["docker", "run", "-d"]
    if pull:
        command.extend(["--pull", pull])
    command.extend([
        "--name", container_name,
        "--add-host=host.docker.internal:host-gateway",
        "-p", f"127.0.0.1:{host_port}:8899",
        "-e", "VLLM_SR_GATEWAY=standalone",
        "-e", "STEP_PLAN_API_KEY",
        "-v", f"{config_path.parent.resolve()}:/app/config",
    ])
    for name, value in (labels or {}).items():
        command.extend(["--label", f"{name}={value}"])
    command.extend([image, "/app/config/router.runtime.yaml"])
    return command


def _docker(
    args: list[str],
    env: Mapping[str, str] | None = None,
    base_env: Mapping[str, str] | None = None,
    timeout: float | None = None,
) -> subprocess.CompletedProcess:
    process_env = dict(os.environ if base_env is None else base_env)
    if env is not None:
        process_env.update(env)
    return subprocess.run(
        args, capture_output=True, text=True, encoding="utf-8", errors="replace", env=process_env,
        timeout=timeout,
    )


class _DockerError(RuntimeError):
    def __init__(self, kind: str, message: str, returncode: int = 1):
        super().__init__(message)
        self.kind = kind
        self.returncode = returncode


def _run_docker(
    args: list[str],
    env: Mapping[str, str] | None = None,
    base_env: Mapping[str, str] | None = None,
    timeout: float | None = None,
) -> subprocess.CompletedProcess:
    try:
        return _docker(args, env=env, base_env=base_env, timeout=timeout)
    except FileNotFoundError as exc:
        if args[0] == "docker":
            message = "Docker CLI not found; install Docker and ensure docker is on PATH"
        else:
            message = f"executable not found: {args[0]}"
        raise _DockerError("cli", message) from exc
    except PermissionError as exc:
        raise _DockerError("permission", f"Docker permission denied while executing {args[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise _DockerError("timeout", f"Docker command timed out while executing {args[0]}") from exc


def _docker_failure_kind(result: subprocess.CompletedProcess) -> str:
    text = f"{result.stderr}\n{result.stdout}".lower()
    if "no such object" in text or "no such container" in text:
        return "missing"
    if any(token in text for token in (
        "permission denied", "operation not permitted", "access denied", "access violation",
        "unauthorized", "forbidden",
    )):
        return "permission"
    if any(token in text for token in (
        "cannot connect to the docker daemon", "cannot connect to docker",
        "is the docker daemon running", "docker daemon is not running",
        "docker desktop is not running", "error during connect",
        "failed to connect to the docker api", "if the daemon is running",
    )):
        return "daemon"
    return "unknown"


def _docker_error(
    result: subprocess.CompletedProcess,
    action: str,
    container_name: str | None = None,
) -> _DockerError:
    kind = _docker_failure_kind(result)
    detail = result.stderr.strip() or result.stdout.strip()
    if kind == "missing" and container_name is not None:
        message = f"container {container_name} does not exist"
    elif kind == "permission":
        message = f"Docker permission denied while attempting to {action}"
    elif kind == "daemon":
        message = f"Docker daemon unavailable while attempting to {action}"
    else:
        message = f"Docker {action} failed"
    if detail:
        message += f": {detail}"
    return _DockerError(kind, message, result.returncode or 1)


def _parse_inspection(result: subprocess.CompletedProcess, container_name: str) -> dict:
    try:
        payload = json.loads(result.stdout)
    except (json.JSONDecodeError, TypeError) as exc:
        raise _DockerError("inspect", f"Docker inspect returned invalid JSON for {container_name}") from exc
    if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
        raise _DockerError("inspect", f"Docker inspect returned an unexpected result for {container_name}")
    return payload[0]


def _inspect_container(container_name: str) -> dict:
    result = _run_docker(["docker", "inspect", container_name])
    if result.returncode != 0:
        raise _docker_error(result, f"inspect container {container_name}", container_name)
    return _parse_inspection(result, container_name)


def _validated_container_id(
    inspection: dict,
    container_name: str,
    label: str,
    value: str,
) -> str:
    actual_name = inspection.get("Name")
    if actual_name not in {container_name, "/" + container_name}:
        raise _DockerError(
            "name",
            f"refusing to manage {container_name}: inspected container name {actual_name!r} does not match",
        )
    config = inspection.get("Config")
    labels = config.get("Labels") if isinstance(config, dict) else None
    if not isinstance(labels, dict) or label not in labels:
        raise _DockerError(
            "owner",
            f"container {container_name} has no owner label {label!r}; refusing to modify it. "
            f"Run `docker inspect {container_name}` and migrate it manually only after confirming ownership.",
        )
    if labels[label] != value:
        raise _DockerError(
            "owner",
            f"container {container_name} owner label {label!r} does not match {value!r}; refusing to modify it",
        )
    image = config.get("Image") if isinstance(config, dict) else None
    if image != IMAGE:
        raise _DockerError(
            "image",
            f"container {container_name} image {image!r} does not match expected image {IMAGE!r}; refusing to modify it",
        )
    container_id = inspection.get("Id")
    if not isinstance(container_id, str) or not re.fullmatch(r"[0-9a-f]{64}", container_id):
        raise _DockerError("inspect", f"Docker inspect did not return a full container ID for {container_name}")
    return container_id


def _stop_and_remove_container(
    container_id: str,
    container_name: str,
    *,
    env: Mapping[str, str] | None = None,
    base_env: Mapping[str, str] | None = None,
    timeout: float | None = None,
) -> None:
    for action in ("stop", "rm"):
        result = _run_docker(
            ["docker", action, container_id], env=env, base_env=base_env, timeout=timeout,
        )
        if result.returncode != 0:
            raise _docker_error(result, f"{action} container {container_name}", container_name)


def start_router(
    env: Mapping[str, str],
    container_name: str = CONTAINER,
    config_dir: Path | None = None,
    template_path: Path | None = None,
    host_port: int = 8899,
    labels: Mapping[str, str] | None = None,
    profile: str = "openai",
    policy: str = "baseline",
    pull: str | None = None,
) -> int:
    resolve_profile(profile)
    resolve_policy(policy)
    api_key = resolve_api_key(env)
    if not api_key:
        print("STEP_PLAN_API_KEY is missing; run scripts/init_credentials.ps1 or set it in .env", file=sys.stderr)
        return 2
    try:
        inspected = _run_docker(["docker", "inspect", container_name])
    except _DockerError as exc:
        print(str(exc), file=sys.stderr)
        return exc.returncode
    if inspected.returncode == 0:
        try:
            _parse_inspection(inspected, container_name)
        except _DockerError as exc:
            print(str(exc), file=sys.stderr)
            return exc.returncode
        print(f"container {container_name} already exists; stop/remove it before starting", file=sys.stderr)
        return 1
    if _docker_failure_kind(inspected) != "missing":
        error = _docker_error(inspected, f"inspect container {container_name}", container_name)
        print(str(error), file=sys.stderr)
        return error.returncode
    config_dir = config_dir or ROOT / "config"
    config_path = render_config(
        template_path or ROOT / "config" / "router.yaml", config_dir / "router.runtime.yaml", env,
        profile=profile, policy=policy,
    )
    try:
        result = _run_docker(
            build_docker_command(config_path, container_name, host_port=host_port, labels=labels, pull=pull),
            env={"STEP_PLAN_API_KEY": api_key},
        )
    except _DockerError as exc:
        print(str(exc), file=sys.stderr)
        return exc.returncode
    if result.returncode != 0:
        error = _docker_error(result, f"start container {container_name}", container_name)
        print(str(error), file=sys.stderr)
        return error.returncode
    print(result.stdout.strip())
    print("Container started; service readiness was not checked.")
    return 0


def cleanup_owned_container(container_name: str, label: str, value: str) -> bool:
    try:
        inspection = _inspect_container(container_name)
        container_id = _validated_container_id(inspection, container_name, label, value)
        _stop_and_remove_container(container_id, container_name)
    except _DockerError as exc:
        if exc.kind == "owner":
            print(str(exc), file=sys.stderr)
        return False
    return True


def stop_router(container_name: str = CONTAINER) -> int:
    try:
        inspection = _inspect_container(container_name)
        container_id = _validated_container_id(inspection, container_name, OWNER_LABEL, OWNER_VALUE)
        _stop_and_remove_container(container_id, container_name)
    except _DockerError as exc:
        print(str(exc), file=sys.stderr)
        return exc.returncode
    print(f"stopped {container_name}")
    return 0


def status_router(container_name: str = CONTAINER) -> int:
    try:
        inspection = _inspect_container(container_name)
        _validated_container_id(inspection, container_name, OWNER_LABEL, OWNER_VALUE)
    except _DockerError as exc:
        print(str(exc), file=sys.stderr)
        return exc.returncode
    state = inspection.get("State")
    status = state.get("Status") if isinstance(state, dict) else None
    if status == "running":
        print(f"running: {container_name}")
    elif isinstance(status, str) and status:
        print(f"{status} (not running): {container_name}")
    else:
        print(f"unknown state (not running): {container_name}")
    return 0


def find_cli(env: Mapping[str, str]) -> str | None:
    if env.get("VLLM_SR_BIN"):
        return env["VLLM_SR_BIN"]
    found = shutil.which("vllm-sr")
    if found:
        return found
    candidates = [
        ROOT / ".venv-system" / ("Scripts/vllm-sr.exe" if os.name == "nt" else "bin/vllm-sr"),
        ROOT / ".venv" / ("Scripts/vllm-sr.exe" if os.name == "nt" else "bin/vllm-sr"),
    ]
    return next((str(path) for path in candidates if path.exists()), None)


def validate_config(
    env: Mapping[str, str], template_path: Path | None = None, profile: str = "openai",
) -> dict:
    resolve_profile(profile)
    cli = find_cli(env)
    if not cli:
        return {"valid": False, "error": "vllm-sr CLI not found; set VLLM_SR_BIN"}
    validation_env = dict(env)
    validation_env.setdefault("STEP_PLAN_BASE_URL", DEFAULT_STEP_PLAN_BASE_URL)
    validation_env.setdefault("STEP5_MODEL_ID", "step-5")
    validation_env.setdefault("STEP37_FLASH_MODEL_ID", "step-3.7-flash")
    validation_env.setdefault("STEP_PLAN_API_KEY", "validation-only")
    validation_env.setdefault("STEP_PLAN_PROTOCOL", "https")
    validation_env.setdefault("PYTHONIOENCODING", "utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        rendered = render_config(
            template_path or ROOT / "config" / "router.yaml", Path(tmp) / "router.runtime.yaml",
            validation_env, profile=profile,
        )
        docker_env = {name: validation_env[name] for name in VALIDATION_DOCKER_ENV if name in validation_env}
        try:
            result = _run_docker([cli, "config", "validate", "--config", str(rendered), "--offline"], env=docker_env)
        except _DockerError as exc:
            return {"valid": False, "error": str(exc)}
    secret = validation_env.get("STEP_PLAN_API_KEY", "")
    return {
        "valid": result.returncode == 0,
        "exit_code": result.returncode,
        "stdout": result.stdout.replace(secret, "***REDACTED***"),
        "stderr": result.stderr.replace(secret, "***REDACTED***"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage the Step Router v0.5.0 container")
    parser.add_argument("action", choices=["start", "stop", "status", "validate"])
    parser.add_argument("--container-name", default=CONTAINER)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="openai")
    args = parser.parse_args(argv)
    if args.action == "stop":
        return stop_router(args.container_name)
    if args.action == "status":
        return status_router(args.container_name)
    env = load_project_env(ROOT)
    if args.action == "start":
        return start_router(env, args.container_name, labels={OWNER_LABEL: OWNER_VALUE}, profile=args.profile)
    result = validate_config(env, profile=args.profile)
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
