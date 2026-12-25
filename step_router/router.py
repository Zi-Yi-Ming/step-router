from __future__ import annotations

import argparse
import json
import os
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
PLACEHOLDERS = ("__STEP_PLAN_BASE_URL__", "__STEP5_MODEL_ID__", "__STEP37_FLASH_MODEL_ID__", "__STEP_PLAN_PROTOCOL__")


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


def render_config(template_path: Path, output_path: Path, env: Mapping[str, str]) -> Path:
    base_url = step_plan_base_url(env)
    protocol = env.get("STEP_PLAN_PROTOCOL", urlsplit(base_url).scheme).strip() or urlsplit(base_url).scheme
    if protocol != urlsplit(base_url).scheme:
        raise ValueError("STEP_PLAN_PROTOCOL must match the endpoint scheme")
    text = template_path.read_text(encoding="utf-8")
    replacements = {
        "__STEP_PLAN_BASE_URL__": base_url,
        "__STEP5_MODEL_ID__": native_model_id(env, "step5"),
        "__STEP37_FLASH_MODEL_ID__": native_model_id(env, "step37-flash"),
        "__STEP_PLAN_PROTOCOL__": protocol,
    }
    for placeholder, value in replacements.items():
        text = text.replace(placeholder, value)
    unresolved = [name for name in PLACEHOLDERS if name in text]
    if unresolved:
        raise ValueError("unresolved template placeholders: " + ", ".join(unresolved))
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
) -> list[str]:
    command = [
        "docker", "run", "-d", "--name", container_name,
        "--add-host=host.docker.internal:host-gateway",
        "-p", f"127.0.0.1:{host_port}:8899",
        "-e", "VLLM_SR_GATEWAY=standalone",
        "-e", "STEP_PLAN_API_KEY",
        "-v", f"{config_path.parent.resolve()}:/app/config",
    ]
    for name, value in (labels or {}).items():
        command.extend(["--label", f"{name}={value}"])
    command.extend([image, "/app/config/router.runtime.yaml"])
    return command


def _docker(args: list[str], env: Mapping[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)


def start_router(
    env: Mapping[str, str],
    container_name: str = CONTAINER,
    config_dir: Path | None = None,
    template_path: Path | None = None,
    host_port: int = 8899,
    labels: Mapping[str, str] | None = None,
) -> int:
    if not resolve_api_key(env):
        print("STEP_PLAN_API_KEY is missing; run scripts/init_credentials.ps1 or set it in .env", file=sys.stderr)
        return 2
    if _docker(["docker", "inspect", container_name]).returncode == 0:
        print(f"container {container_name} already exists; stop/remove it before starting", file=sys.stderr)
        return 1
    config_dir = config_dir or ROOT / "config"
    config_path = render_config(template_path or ROOT / "config" / "router.yaml", config_dir / "router.runtime.yaml", env)
    runtime_env = dict(env)
    runtime_env["STEP_PLAN_API_KEY"] = resolve_api_key(env)
    result = _docker(build_docker_command(config_path, container_name, host_port=host_port, labels=labels), env=runtime_env)
    if result.returncode != 0:
        print(result.stderr.strip(), file=sys.stderr)
        return result.returncode
    print(result.stdout.strip())
    return 0


def cleanup_owned_container(container_name: str, label: str, value: str) -> bool:
    inspect = _docker(["docker", "inspect", container_name, "--format", '{{index .Config.Labels "' + label + '"}}'])
    if inspect.returncode != 0 or inspect.stdout.strip() != value:
        return False
    stopped = _docker(["docker", "stop", container_name])
    if stopped.returncode != 0:
        return False
    removed = _docker(["docker", "rm", container_name])
    return removed.returncode == 0


def stop_router(container_name: str = CONTAINER) -> int:
    stop = _docker(["docker", "stop", container_name])
    if stop.returncode != 0:
        print(stop.stderr.strip(), file=sys.stderr)
        return stop.returncode
    remove = _docker(["docker", "rm", container_name])
    if remove.returncode != 0:
        print(remove.stderr.strip(), file=sys.stderr)
        return remove.returncode
    print(f"stopped {container_name}")
    return 0


def status_router(container_name: str = CONTAINER) -> int:
    result = _docker(["docker", "inspect", container_name, "--format", "{{.State.Status}} {{.Config.Image}} {{.Image}}"])
    if result.returncode != 0:
        print("not running")
        return 1
    print(result.stdout.strip())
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


def validate_config(env: Mapping[str, str], template_path: Path | None = None) -> dict:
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
        rendered = render_config(template_path or ROOT / "config" / "router.yaml", Path(tmp) / "router.runtime.yaml", validation_env)
        result = _docker([cli, "config", "validate", "--config", str(rendered), "--offline"], env=validation_env)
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
    args = parser.parse_args(argv)
    env = load_project_env(ROOT)
    if args.action == "start":
        return start_router(env, args.container_name)
    if args.action == "stop":
        return stop_router(args.container_name)
    if args.action == "status":
        return status_router(args.container_name)
    result = validate_config(env)
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
