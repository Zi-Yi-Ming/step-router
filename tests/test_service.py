from __future__ import annotations

import contextlib
import io
import json
import os
import re
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from step_router import launcher, router, service, step_code

FULL_ID = "a" * 64
IMAGE_ID = "sha256:" + "b" * 64
REQUIRED = set(step_code.REQUIRED_MODELS)
SECRET = "sk-synthetic-service-secret-123456"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def base_labels(fingerprint: str, attempt: str | None = None) -> dict[str, str]:
    labels = {
        router.OWNER_LABEL: router.OWNER_VALUE,
        service.PURPOSE_LABEL: service.PURPOSE_VALUE,
        service.PROFILE_LABEL: service.PROFILE_VALUE,
        service.CONFIG_LABEL: fingerprint,
    }
    if attempt is not None:
        labels[service.ATTEMPT_LABEL] = attempt
    return labels


def make_container(
    *,
    container_id: str = FULL_ID,
    name: str = service.CONTAINER,
    labels: dict[str, str],
    state: str = "running",
    image_id: str = IMAGE_ID,
    host_port: int = 8899,
    host_ip: str = "127.0.0.1",
    image: str = router.IMAGE,
    extra_bindings: dict | None = None,
    host_bindings: dict | None = None,
    network_ports: dict | None = None,
) -> dict:
    if host_bindings is None:
        host_bindings = {"8899/tcp": [{"HostIp": host_ip, "HostPort": str(host_port)}]}
    if extra_bindings:
        host_bindings = {**host_bindings, **extra_bindings}
    payload = {
        "Id": container_id,
        "Image": image_id,
        "Name": "/" + name,
        "Config": {"Image": image, "Labels": labels},
        "State": {"Status": state},
        "HostConfig": {"PortBindings": host_bindings},
    }
    if network_ports is not None:
        payload["NetworkSettings"] = {"Ports": network_ports}
    elif state == "running":
        payload["NetworkSettings"] = {
            "Ports": {"8899/tcp": [{"HostIp": host_ip, "HostPort": str(host_port)}]},
        }
    return payload


class FakeDocker:
    """ID-aware Docker fake with name uniqueness and attempt-label queries."""

    def __init__(self, host_port: int = 8899, next_id: str = FULL_ID):
        self.host_port = host_port
        self.image_id: str | None = IMAGE_ID
        self.daemon_error: str | None = None
        self.containers: dict[str, dict] = {}
        self.names: dict[str, str] = {}
        self.calls: list[tuple[list[str], dict | None, dict | None]] = []
        self.run_lock = threading.Lock()
        self.run_error: str | None = None
        self.run_partial = False
        self.run_output_override: str | None = None
        self.run_timeout = False
        self.run_timeout_creates = False
        self.run_timeout_other_id: str | None = None
        self.run_interrupt = False
        self.ps_error: bool = False
        self.ps_output_override: str | None = None
        self.inspect_error_ids: set[str] = set()
        self.stop_error: str | None = None
        self.stop_timeout = False
        self.rm_error: str | None = None
        self._next_ids = [next_id] + [f"{index:064x}" for index in range(1, 500)]

    def install(self, test: unittest.TestCase) -> None:
        patcher = patch("step_router.router._docker", side_effect=self.handle)
        patcher.start()
        test.addCleanup(patcher.stop)

    def add(self, container: dict, *, bind_name: bool = True) -> None:
        self.containers[container["Id"]] = container
        if bind_name:
            self.names[container["Name"].lstrip("/")] = container["Id"]

    def commands(self, *prefix: str) -> list[list[str]]:
        return [args for args, _env, _base in self.calls if args[: len(prefix)] == list(prefix)]

    def _new_id(self) -> str:
        return self._next_ids.pop(0)

    def handle(self, args, env=None, base_env=None, timeout=None):
        args = list(args)
        self.calls.append((args, dict(env) if env is not None else None,
                           dict(base_env) if base_env is not None else None))
        if self.daemon_error:
            return subprocess.CompletedProcess(args, 1, "", self.daemon_error)
        if args[:2] == ["docker", "inspect"]:
            target = args[2]
            if target in self.inspect_error_ids:
                return subprocess.CompletedProcess(args, 1, "", "Cannot connect to the Docker daemon")
            container_id = target if target in self.containers else self.names.get(target)
            if container_id is None:
                return subprocess.CompletedProcess(args, 1, "", f"Error: No such object: {target}")
            return subprocess.CompletedProcess(args, 0, json.dumps([self.containers[container_id]]), "")
        if args[:3] == ["docker", "image", "inspect"]:
            if self.image_id is None:
                return subprocess.CompletedProcess(args, 1, "", "Error response from daemon: No such image: " + router.IMAGE)
            return subprocess.CompletedProcess(args, 0, self.image_id + "\n", "")
        if args[:2] == ["docker", "info"]:
            return subprocess.CompletedProcess(args, 0, "29.4.3\n", "")
        if args[:2] == ["docker", "ps"]:
            if self.ps_error:
                return subprocess.CompletedProcess(args, 1, "", "Cannot connect to the Docker daemon")
            if self.ps_output_override is not None:
                return subprocess.CompletedProcess(args, 0, self.ps_output_override, "")
            filters = [args[index + 1] for index, token in enumerate(args) if token == "--filter"]
            label_filters = [f.split("=", 1)[1] for f in filters if f.startswith("label=")]
            ids = []
            for container_id, container in self.containers.items():
                labels = container.get("Config", {}).get("Labels", {}) or {}
                if all(f"{name}={value}" in {f"{k}={v}" for k, v in labels.items()} for name_value in label_filters
                       for name, _, value in [name_value.partition("=")]):
                    ids.append(container_id)
            return subprocess.CompletedProcess(args, 0, "\n".join(ids) + ("\n" if ids else ""), "")
        if args[:2] == ["docker", "run"]:
            with self.run_lock:
                return self._handle_run(args)
        if args[:2] == ["docker", "stop"]:
            if self.stop_timeout:
                raise subprocess.TimeoutExpired(args, timeout)
            if self.stop_error:
                return subprocess.CompletedProcess(args, 1, "", self.stop_error)
            container_id = args[2]
            container = self.containers.get(container_id)
            if container is None:
                return subprocess.CompletedProcess(args, 1, "", f"Error: No such container: {container_id}")
            container["State"]["Status"] = "exited"
            return subprocess.CompletedProcess(args, 0, container_id + "\n", "")
        if args[:2] == ["docker", "rm"]:
            if self.rm_error:
                return subprocess.CompletedProcess(args, 1, "", self.rm_error)
            container_id = args[2]
            container = self.containers.pop(container_id, None)
            if container is None:
                return subprocess.CompletedProcess(args, 1, "", f"Error: No such container: {container_id}")
            name = container["Name"].lstrip("/")
            if self.names.get(name) == container_id:
                self.names.pop(name, None)
            return subprocess.CompletedProcess(args, 0, container_id + "\n", "")
        raise AssertionError(f"unexpected docker command: {args}")

    def _handle_run(self, args: list[str]):
        name = service.CONTAINER
        labels: dict[str, str] = {}
        port = self.host_port
        for index, token in enumerate(args):
            if token == "--name":
                name = args[index + 1]
            elif token == "--label":
                label_name, _, value = args[index + 1].partition("=")
                labels[label_name] = value
            elif token == "-p":
                port = int(args[index + 1].split(":")[1])
        if name in self.names:
            if self.run_partial:
                container_id = self._new_id()
                self.add(make_container(container_id=container_id, name=name + "-partial", labels=labels, host_port=port))
            return subprocess.CompletedProcess(
                args, 1, "", f"docker: Error response from daemon: Conflict. The container name \"/{name}\" is already in use",
            )
        if self.run_interrupt:
            if self.run_timeout_creates:
                container_id = self._new_id()
                self.add(make_container(container_id=container_id, name=name, labels=labels, host_port=port))
            raise KeyboardInterrupt()
        if self.run_timeout:
            if self.run_timeout_other_id is not None:
                self.add(make_container(
                    container_id=self.run_timeout_other_id, name=name,
                    labels=base_labels("f" * 64, attempt="e" * 32), host_port=port,
                ))
            elif self.run_timeout_creates:
                container_id = self._new_id()
                self.add(make_container(container_id=container_id, name=name, labels=labels, host_port=port))
            raise subprocess.TimeoutExpired(args, 1)
        container_id = self._new_id()
        container = make_container(container_id=container_id, name=name, labels=labels, host_port=port)
        self.add(container)
        if self.run_partial:
            return subprocess.CompletedProcess(args, 1, "", "docker: Error response from daemon: driver failed programming external connectivity")
        if self.run_error:
            self.containers.pop(container_id, None)
            self.names.pop(name, None)
            return subprocess.CompletedProcess(args, 1, "", self.run_error)
        output = self.run_output_override if self.run_output_override is not None else container_id + "\n"
        return subprocess.CompletedProcess(args, 0, output, "")


class ServiceLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.paths = step_code.product_paths(self.root / "home")
        self.host_port = free_port()
        self.base_url = service.base_url_for_port(self.host_port)
        self.fingerprint = service.config_fingerprint({})
        self.env = {"STEP_PLAN_API_KEY": "sk-synthetic-router-key"}

    def test_reuses_running_compatible_container_without_starting_another(self):
        docker = FakeDocker(self.host_port)
        docker.add(make_container(
            labels=base_labels(self.fingerprint, attempt="f" * 32), host_port=self.host_port,
        ))
        docker.install(self)
        with patch.object(service, "fetch_models", return_value=(True, REQUIRED)):
            result = service.ensure_service(self.env, self.paths, host_port=self.host_port)
        self.assertEqual(result.container_id, FULL_ID)
        self.assertEqual(result.base_url, self.base_url)
        self.assertEqual(docker.commands("docker", "run"), [])
        self.assertEqual(docker.commands("docker", "stop"), [])

    def test_reuses_running_container_when_shell_has_no_api_key(self):
        docker = FakeDocker(self.host_port)
        docker.add(make_container(labels=base_labels(self.fingerprint), host_port=self.host_port))
        docker.install(self)
        with patch.object(service, "fetch_models", return_value=(True, REQUIRED)):
            result = service.ensure_service({}, self.paths, host_port=self.host_port)
        self.assertEqual(result.container_id, FULL_ID)
        self.assertEqual(docker.commands("docker", "run"), [])

    def test_starts_once_with_attempt_identity_and_never_pulls_implicitly(self):
        docker = FakeDocker(self.host_port)
        docker.install(self)
        with patch.dict(os.environ, {"STEP_PLAN_API_KEY": SECRET, "STEP_BASE_URL": "https://example.invalid"}), \
                patch.object(service, "fetch_models", return_value=(True, REQUIRED)):
            result = service.ensure_service(self.env, self.paths, host_port=self.host_port)
        self.assertEqual(result.container_id, FULL_ID)
        runs = docker.commands("docker", "run")
        self.assertEqual(len(runs), 1)
        command = runs[0]
        self.assertEqual(command[:5], ["docker", "run", "-d", "--pull", "never"])
        self.assertIn(f"127.0.0.1:{self.host_port}:8899", command)
        self.assertIn("step_router.owner=step-router", command)
        self.assertIn("step_router.purpose=step-code", command)
        self.assertIn("step_router.profile=messages", command)
        self.assertIn(f"step_router.config_sha256={self.fingerprint}", command)
        attempt_labels = [token for token in command if token.startswith("step_router.attempt=")]
        self.assertEqual(len(attempt_labels), 1)
        attempt = attempt_labels[0].split("=", 1)[1]
        self.assertRegex(attempt, r"^[0-9a-f]{32}$")
        self.assertNotIn("sk-synthetic-router-key", " ".join(command))
        # Docker CLI subprocesses never inherit Step variables; only docker run
        # receives the key by name.
        for args, env, base_env in docker.calls:
            if args[:2] == ["docker", "run"]:
                self.assertEqual(env, {"STEP_PLAN_API_KEY": "sk-synthetic-router-key"})
            else:
                self.assertIsNone(env)
            self.assertNotIn("STEP_PLAN_API_KEY", base_env or {})
            self.assertNotIn("STEP_BASE_URL", base_env or {})
        rendered = (self.paths.runtime_config_dir / "router.runtime.yaml").read_text(encoding="utf-8")
        self.assertIn("api_format: messages", rendered)
        self.assertNotIn("sk-synthetic-router-key", rendered)

    def test_missing_credential_blocks_start_with_exit_code_2(self):
        docker = FakeDocker(self.host_port)
        docker.install(self)
        with self.assertRaises(service.ServiceError) as raised:
            service.ensure_service({}, self.paths, host_port=self.host_port)
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("STEP_PLAN_API_KEY", str(raised.exception))
        self.assertEqual(docker.commands("docker", "run"), [])

    def test_missing_local_image_reports_pull_hint_without_running(self):
        docker = FakeDocker(self.host_port)
        docker.image_id = None
        docker.install(self)
        with self.assertRaises(service.ServiceError) as raised:
            service.ensure_service(self.env, self.paths, host_port=self.host_port)
        self.assertIn("docker pull", str(raised.exception))
        self.assertEqual(docker.commands("docker", "run"), [])

    def test_docker_daemon_unavailable_is_reported(self):
        docker = FakeDocker(self.host_port)
        docker.daemon_error = "Cannot connect to the Docker daemon at npipe:////./pipe/dockerDesktopLinuxEngine"
        docker.install(self)
        with self.assertRaises(service.ServiceError) as raised:
            service.ensure_service(self.env, self.paths, host_port=self.host_port)
        self.assertIn("daemon", str(raised.exception).lower())
        self.assertEqual(docker.commands("docker", "run"), [])

    def test_port_conflict_reports_clear_message_and_does_not_run(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker:
            blocker.bind(("127.0.0.1", 0))
            blocker.listen(1)
            port = int(blocker.getsockname()[1])
            docker = FakeDocker(port)
            docker.install(self)
            with self.assertRaises(service.ServiceError) as raised:
                service.ensure_service(self.env, self.paths, host_port=port)
        self.assertIn(f"127.0.0.1:{port}", str(raised.exception))
        self.assertIn("already in use", str(raised.exception))
        self.assertEqual(docker.commands("docker", "run"), [])

    def test_rejects_container_with_wrong_profile_or_foreign_owner(self):
        cases = {
            "openai-profile": base_labels(self.fingerprint) | {service.PROFILE_LABEL: "openai"},
            "no-purpose": {k: v for k, v in base_labels(self.fingerprint).items() if k != service.PURPOSE_LABEL},
            "no-owner": {k: v for k, v in base_labels(self.fingerprint).items() if k != router.OWNER_LABEL},
            "other-owner": base_labels(self.fingerprint) | {router.OWNER_LABEL: "someone-else"},
        }
        for name, labels in cases.items():
            with self.subTest(case=name):
                docker = FakeDocker(self.host_port)
                docker.add(make_container(labels=labels, host_port=self.host_port))
                docker.install(self)
                with self.assertRaises(service.ServiceError):
                    service.ensure_service(self.env, self.paths, host_port=self.host_port)
                self.assertEqual(docker.commands("docker", "run"), [])
                self.assertEqual(docker.commands("docker", "stop"), [])

    def test_rejects_port_mapping_mismatch(self):
        docker = FakeDocker(self.host_port)
        docker.add(make_container(labels=base_labels(self.fingerprint), host_port=self.host_port + 1))
        docker.install(self)
        with self.assertRaises(service.ServiceError) as raised:
            service.ensure_service(self.env, self.paths, host_port=self.host_port)
        self.assertIn("does not map", str(raised.exception))

    def test_port_mapping_requires_explicit_loopback_and_no_extra_ports(self):
        cases = {
            "empty-host-ip": make_container(labels=base_labels(self.fingerprint), host_port=self.host_port, host_ip=""),
            "wildcard": make_container(labels=base_labels(self.fingerprint), host_port=self.host_port, host_ip="0.0.0.0"),
            "ipv6-any": make_container(labels=base_labels(self.fingerprint), host_port=self.host_port, host_ip="::"),
            "extra-binding": make_container(
                labels=base_labels(self.fingerprint), host_port=self.host_port,
                extra_bindings={"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "8080"}]},
            ),
            "network-mismatch": make_container(
                labels=base_labels(self.fingerprint), host_port=self.host_port,
                network_ports={"8899/tcp": [{"HostIp": "0.0.0.0", "HostPort": str(self.host_port)}]},
            ),
            "missing-host-binding": make_container(
                labels=base_labels(self.fingerprint), host_port=self.host_port, host_bindings={},
            ),
        }
        for name, container in cases.items():
            with self.subTest(case=name):
                docker = FakeDocker(self.host_port)
                docker.add(container)
                docker.install(self)
                with self.assertRaises(service.ServiceError) as raised:
                    service.ensure_service(self.env, self.paths, host_port=self.host_port)
                self.assertIn("does not map", str(raised.exception))
                self.assertEqual(docker.commands("docker", "stop"), [])
                self.assertEqual(docker.commands("docker", "rm"), [])

    def test_accepts_matching_host_and_network_port_mappings(self):
        docker = FakeDocker(self.host_port)
        docker.add(make_container(
            labels=base_labels(self.fingerprint), host_port=self.host_port,
            network_ports={"8899/tcp": [{"HostIp": "127.0.0.1", "HostPort": str(self.host_port)}]},
        ))
        docker.install(self)
        with patch.object(service, "fetch_models", return_value=(True, REQUIRED)):
            result = service.ensure_service(self.env, self.paths, host_port=self.host_port)
        self.assertEqual(result.container_id, FULL_ID)

    def test_accepts_declared_but_unpublished_network_ports(self):
        docker = FakeDocker(self.host_port)
        docker.add(make_container(
            labels=base_labels(self.fingerprint), host_port=self.host_port,
            network_ports={
                "8899/tcp": [{"HostIp": "127.0.0.1", "HostPort": str(self.host_port)}],
                "50051/tcp": None,
                "8080/tcp": None,
                "9190/tcp": None,
            },
        ))
        docker.install(self)
        with patch.object(service, "fetch_models", return_value=(True, REQUIRED)):
            result = service.ensure_service(self.env, self.paths, host_port=self.host_port)
        self.assertEqual(result.container_id, FULL_ID)

    def test_running_container_requires_complete_matching_network_port_evidence(self):
        valid = make_container(labels=base_labels(self.fingerprint), host_port=self.host_port)
        cases = {}
        missing = json.loads(json.dumps(valid))
        missing.pop("NetworkSettings")
        cases["missing-network-settings"] = missing
        for name, network in (
            ("missing-ports", {}),
            ("null-ports", {"Ports": None}),
            ("empty-ports", {"Ports": {}}),
            ("null-8899", {"Ports": {"8899/tcp": None}}),
            ("mismatch", {"Ports": {"8899/tcp": [{"HostIp": "127.0.0.1", "HostPort": str(self.host_port + 1)}]}}),
        ):
            item = json.loads(json.dumps(valid))
            item["NetworkSettings"] = network
            cases[name] = item
        for name, container in cases.items():
            with self.subTest(case=name):
                docker = FakeDocker(self.host_port)
                docker.add(container)
                docker.install(self)
                with self.assertRaises(service.ServiceError) as raised:
                    service.ensure_service(self.env, self.paths, host_port=self.host_port)
                self.assertIn("does not map", str(raised.exception))
                self.assertEqual(docker.commands("docker", "stop"), [])
                self.assertEqual(docker.commands("docker", "rm"), [])

    def test_rejects_real_extra_network_binding_and_untrusted_declared_port_shapes(self):
        cases = {
            "real-extra": {
                "8899/tcp": [{"HostIp": "127.0.0.1", "HostPort": str(self.host_port)}],
                "8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "8080"}],
            },
            "empty-extra": {
                "8899/tcp": [{"HostIp": "127.0.0.1", "HostPort": str(self.host_port)}],
                "8080/tcp": [],
            },
            "string-extra": {
                "8899/tcp": [{"HostIp": "127.0.0.1", "HostPort": str(self.host_port)}],
                "8080/tcp": "declared",
            },
        }
        for name, ports in cases.items():
            with self.subTest(case=name):
                docker = FakeDocker(self.host_port)
                docker.add(make_container(
                    labels=base_labels(self.fingerprint), host_port=self.host_port, network_ports=ports,
                ))
                docker.install(self)
                with self.assertRaises(service.ServiceError) as raised:
                    service.ensure_service(self.env, self.paths, host_port=self.host_port)
                self.assertIn("does not map", str(raised.exception))
                self.assertEqual(docker.commands("docker", "stop"), [])
                self.assertEqual(docker.commands("docker", "rm"), [])

    def test_stopped_and_created_containers_cleanup_with_empty_network_ports(self):
        for state in ("exited", "created"):
            with self.subTest(state=state):
                docker = FakeDocker(self.host_port)
                docker.add(make_container(
                    labels=base_labels(self.fingerprint), host_port=self.host_port,
                    state=state, network_ports={},
                ))
                docker.install(self)
                with redirect_stdout(io.StringIO()):
                    code = service.stop_service(host_port=self.host_port)
                self.assertEqual(code, 0)
                self.assertEqual(docker.commands("docker", "stop"), [["docker", "stop", FULL_ID]])
                self.assertEqual(docker.commands("docker", "rm"), [["docker", "rm", FULL_ID]])

    def test_rejects_image_id_mismatch(self):
        docker = FakeDocker(self.host_port)
        docker.add(make_container(
            labels=base_labels(self.fingerprint), host_port=self.host_port, image_id="sha256:" + "d" * 64,
        ))
        docker.install(self)
        with self.assertRaises(service.ServiceError) as raised:
            service.ensure_service(self.env, self.paths, host_port=self.host_port)
        self.assertIn("image", str(raised.exception).lower())
        self.assertEqual(docker.commands("docker", "run"), [])

    def test_rejects_stale_configuration_without_replacing_running_service(self):
        docker = FakeDocker(self.host_port)
        docker.add(make_container(labels=base_labels(self.fingerprint.replace("0", "1", 1)), host_port=self.host_port))
        docker.install(self)
        with self.assertRaises(service.ServiceError) as raised:
            service.ensure_service(self.env, self.paths, host_port=self.host_port)
        message = str(raised.exception)
        self.assertIn("different router configuration", message)
        self.assertIn("sr stop", message)
        self.assertEqual(docker.commands("docker", "run"), [])
        self.assertEqual(docker.commands("docker", "stop"), [])

    def test_stopped_owned_container_is_reported(self):
        docker = FakeDocker(self.host_port)
        docker.add(make_container(labels=base_labels(self.fingerprint), host_port=self.host_port, state="exited"))
        docker.install(self)
        with self.assertRaises(service.ServiceError) as raised:
            service.ensure_service(self.env, self.paths, host_port=self.host_port)
        self.assertIn("not running", str(raised.exception))
        self.assertEqual(docker.commands("docker", "run"), [])

    def test_readiness_timeout_removes_only_the_container_it_created(self):
        docker = FakeDocker(self.host_port)
        docker.install(self)
        with patch.object(service, "fetch_models", return_value=(False, "Connection refused")), \
                patch.object(service, "READY_POLL", 0.01):
            with self.assertRaises(service.ServiceError) as raised:
                service.ensure_service(self.env, self.paths, host_port=self.host_port, ready_timeout=0.05)
        self.assertIn("did not become ready", str(raised.exception))
        self.assertEqual(docker.commands("docker", "stop"), [["docker", "stop", FULL_ID]])
        self.assertEqual(docker.commands("docker", "rm"), [["docker", "rm", FULL_ID]])

    def test_run_failure_without_created_container_does_nothing(self):
        docker = FakeDocker(self.host_port)
        docker.run_error = "docker: Error response from daemon: Ports are not available"
        docker.install(self)
        with self.assertRaises(service.ServiceError):
            service.ensure_service(self.env, self.paths, host_port=self.host_port)
        self.assertEqual(docker.commands("docker", "stop"), [])
        self.assertEqual(docker.commands("docker", "rm"), [])

    def test_run_timeout_cleans_container_created_before_timeout(self):
        docker = FakeDocker(self.host_port)
        docker.run_timeout = True
        docker.run_timeout_creates = True
        docker.install(self)
        with self.assertRaises(service.ServiceError) as raised:
            service.ensure_service(self.env, self.paths, host_port=self.host_port)
        self.assertIn("timed out", str(raised.exception))
        self.assertIn("cleanup: removed", str(raised.exception).lower())
        self.assertEqual(docker.commands("docker", "stop"), [["docker", "stop", FULL_ID]])
        self.assertEqual(docker.commands("docker", "rm"), [["docker", "rm", FULL_ID]])
        self.assertEqual(docker.containers, {})

    def test_run_timeout_without_container_reports_not_found_after_bounded_recheck(self):
        docker = FakeDocker(self.host_port)
        docker.run_timeout = True
        docker.install(self)
        with patch.object(service, "ATTEMPT_CLEANUP_RECHECK_DELAY", 0):
            with self.assertRaises(service.ServiceError) as raised:
                service.ensure_service(self.env, self.paths, host_port=self.host_port)
        self.assertIn("timed out", str(raised.exception))
        self.assertIn("cleanup: not found", str(raised.exception).lower())
        self.assertGreaterEqual(len(docker.commands("docker", "ps")), 2)
        self.assertEqual(docker.commands("docker", "stop"), [])
        self.assertEqual(docker.commands("docker", "rm"), [])

    def test_run_timeout_never_deletes_other_terminal_same_name_container(self):
        docker = FakeDocker(self.host_port)
        other_id = "c" * 64
        docker.run_timeout = True
        docker.run_timeout_other_id = other_id
        docker.install(self)
        with patch.object(service, "ATTEMPT_CLEANUP_RECHECK_DELAY", 0):
            with self.assertRaises(service.ServiceError) as raised:
                service.ensure_service(self.env, self.paths, host_port=self.host_port)
        self.assertIn("timed out", str(raised.exception))
        self.assertEqual(docker.commands("docker", "stop"), [])
        self.assertEqual(docker.commands("docker", "rm"), [])
        self.assertIn(other_id, docker.containers)

    def test_run_timeout_cleanup_query_failure_is_unconfirmed_and_preserves_original(self):
        docker = FakeDocker(self.host_port)
        docker.run_timeout = True
        docker.run_timeout_creates = True
        docker.ps_error = True
        docker.install(self)
        with self.assertRaises(service.ServiceError) as raised:
            service.ensure_service(self.env, self.paths, host_port=self.host_port)
        message = str(raised.exception)
        self.assertIn("timed out", message)
        self.assertIn("cleanup: unconfirmed", message.lower())
        self.assertEqual(docker.commands("docker", "stop"), [])
        self.assertEqual(docker.commands("docker", "rm"), [])
        self.assertIn(FULL_ID, docker.containers)

    def test_run_timeout_multiple_attempt_candidates_are_not_deleted(self):
        docker = FakeDocker(self.host_port)
        docker.run_timeout = True
        docker.run_timeout_creates = True
        other_id = "d" * 64
        docker.ps_output_override = f"{FULL_ID}\n{other_id}\n"
        docker.install(self)
        with self.assertRaises(service.ServiceError) as raised:
            service.ensure_service(self.env, self.paths, host_port=self.host_port)
        self.assertIn("cleanup: unconfirmed", str(raised.exception).lower())
        self.assertEqual(docker.commands("docker", "stop"), [])
        self.assertEqual(docker.commands("docker", "rm"), [])
        self.assertIn(FULL_ID, docker.containers)

    def test_cleanup_identity_mismatch_is_unconfirmed_and_never_deletes(self):
        docker = FakeDocker(self.host_port)
        docker.run_partial = True
        docker.ps_output_override = f"{FULL_ID}\n"
        original_handle = docker.handle

        def mismatched_handle(args, env=None, base_env=None, timeout=None):
            result = original_handle(args, env=env, base_env=base_env, timeout=timeout)
            if args[:2] == ["docker", "inspect"] and args[2] == FULL_ID and result.returncode == 0:
                payload = json.loads(result.stdout)
                payload[0]["Config"]["Labels"][service.ATTEMPT_LABEL] = "f" * 32
                return subprocess.CompletedProcess(args, 0, json.dumps(payload), "")
            return result

        docker.handle = mismatched_handle
        docker.install(self)
        with self.assertRaises(service.ServiceError) as raised:
            service.ensure_service(self.env, self.paths, host_port=self.host_port)
        self.assertIn("cleanup: unconfirmed", str(raised.exception).lower())
        self.assertEqual(docker.commands("docker", "stop"), [])
        self.assertEqual(docker.commands("docker", "rm"), [])
        self.assertIn(FULL_ID, docker.containers)

    def test_cleanup_inspect_failure_does_not_mask_initial_run_failure(self):
        docker = FakeDocker(self.host_port)
        docker.run_partial = True
        docker.inspect_error_ids = {FULL_ID}
        docker.install(self)
        with self.assertRaises(service.ServiceError) as raised:
            service.ensure_service(self.env, self.paths, host_port=self.host_port)
        message = str(raised.exception)
        self.assertIn("driver failed programming external connectivity", message)
        self.assertIn("cleanup: unconfirmed", message.lower())
        self.assertEqual(docker.commands("docker", "stop"), [])
        self.assertEqual(docker.commands("docker", "rm"), [])
        self.assertIn(FULL_ID, docker.containers)

    def test_run_interrupt_reports_successful_cleanup(self):
        docker = FakeDocker(self.host_port)
        docker.run_interrupt = True
        docker.run_timeout_creates = True
        docker.install(self)
        with self.assertRaises(service.ServiceError) as raised:
            service.ensure_service(self.env, self.paths, host_port=self.host_port)
        self.assertEqual(raised.exception.code, 130)
        self.assertIn("cleanup: removed", str(raised.exception).lower())
        self.assertEqual(docker.commands("docker", "stop"), [["docker", "stop", FULL_ID]])

    def test_run_interrupt_reports_cleanup_failure_without_claiming_success(self):
        docker = FakeDocker(self.host_port)
        docker.run_interrupt = True
        docker.run_timeout_creates = True
        docker.stop_error = "daemon stopped responding"
        docker.install(self)
        with self.assertRaises(service.ServiceError) as raised:
            service.ensure_service(self.env, self.paths, host_port=self.host_port)
        self.assertEqual(raised.exception.code, 130)
        self.assertIn("cleanup: failed", str(raised.exception).lower())
        self.assertNotIn("were cleaned up", str(raised.exception).lower())
        self.assertIn(FULL_ID, docker.containers)

    def test_readiness_interrupt_reports_cleanup_failure_without_claiming_success(self):
        docker = FakeDocker(self.host_port)
        docker.stop_error = "daemon stopped responding"
        docker.install(self)

        def interrupt(*_args, **_kwargs):
            raise KeyboardInterrupt()

        with patch.object(service, "fetch_models", side_effect=interrupt):
            with self.assertRaises(service.ServiceError) as raised:
                service.ensure_service(self.env, self.paths, host_port=self.host_port)
        self.assertEqual(raised.exception.code, 130)
        self.assertIn("cleanup: failed", str(raised.exception).lower())
        self.assertNotIn("were cleaned up", str(raised.exception).lower())

    def test_cleanup_timeout_does_not_mask_initial_run_failure(self):
        docker = FakeDocker(self.host_port)
        docker.run_partial = True
        docker.stop_timeout = True
        docker.install(self)
        with self.assertRaises(service.ServiceError) as raised:
            service.ensure_service(self.env, self.paths, host_port=self.host_port)
        message = str(raised.exception)
        self.assertIn("driver failed programming external connectivity", message)
        self.assertIn("cleanup: failed", message.lower())
        self.assertIn("timed out", message.lower())

    def test_name_conflict_never_deletes_another_instances_container(self):
        docker = FakeDocker(self.host_port)
        other_id = "c" * 64
        docker.add(make_container(
            container_id=other_id, labels=base_labels(self.fingerprint, attempt="e" * 32), host_port=self.host_port,
        ))
        # Force our inspect to report missing once, simulating a race where
        # another instance creates the same name between inspect and run.
        original_handle = docker.handle

        def racing_handle(args, env=None, base_env=None, timeout=None):
            if args[:2] == ["docker", "inspect"] and args[2] == service.CONTAINER and not getattr(docker, "_raced", False):
                docker._raced = True
                docker.calls.append((list(args), None, dict(base_env) if base_env is not None else None))
                return subprocess.CompletedProcess(list(args), 1, "", "Error: No such object: " + service.CONTAINER)
            return original_handle(args, env=env, base_env=base_env, timeout=timeout)

        docker.handle = racing_handle
        docker.install(self)
        with self.assertRaises(service.ServiceError) as raised:
            service.ensure_service(self.env, self.paths, host_port=self.host_port)
        self.assertIn("Conflict", str(raised.exception))
        self.assertEqual(docker.commands("docker", "stop"), [])
        self.assertEqual(docker.commands("docker", "rm"), [])
        self.assertIn(other_id, docker.containers)

    def test_two_product_roots_racing_create_one_container_and_fail_safe(self):
        other_paths = step_code.product_paths(self.root / "home-2")
        docker = FakeDocker(self.host_port)
        docker.install(self)
        barrier = threading.Barrier(2)
        original_handle = docker.handle

        def slow_inspect(args, env=None, base_env=None, timeout=None):
            if args[:2] == ["docker", "inspect"] and args[2] == service.CONTAINER:
                try:
                    barrier.wait(timeout=5)
                except threading.BrokenBarrierError:
                    pass
            return original_handle(args, env=env, base_env=base_env, timeout=timeout)

        docker.handle = slow_inspect
        results: list = []
        errors: list[BaseException] = []

        def worker(paths):
            try:
                results.append(service.ensure_service(self.env, paths, host_port=self.host_port, ready_timeout=2))
            except BaseException as exc:  # pragma: no cover - asserted below
                errors.append(exc)

        with patch.object(service, "fetch_models", side_effect=lambda *a, **k: (True, REQUIRED)), \
                patch.object(service, "port_available", return_value=True):
            threads = [threading.Thread(target=worker, args=(paths,)) for paths in (self.paths, other_paths)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)
        self.assertEqual(len(results), 1)
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], service.ServiceError)
        self.assertEqual(len(docker.containers), 1)
        self.assertEqual(docker.commands("docker", "stop"), [])
        self.assertEqual(docker.commands("docker", "rm"), [])

    def test_partial_run_failure_cleans_only_attempt_labeled_container(self):
        docker = FakeDocker(self.host_port)
        docker.run_partial = True
        docker.install(self)
        with self.assertRaises(service.ServiceError):
            service.ensure_service(self.env, self.paths, host_port=self.host_port)
        stops = docker.commands("docker", "stop")
        self.assertEqual(len(stops), 1)
        self.assertEqual(stops[0][2], FULL_ID)
        self.assertRegex(stops[0][2], r"^[0-9a-f]{64}$")
        self.assertEqual(docker.containers, {})

    def test_run_success_without_full_id_is_rejected_and_cleaned_by_attempt(self):
        docker = FakeDocker(self.host_port)
        docker.run_output_override = "not-an-id\n"
        docker.install(self)
        with self.assertRaises(service.ServiceError) as raised:
            service.ensure_service(self.env, self.paths, host_port=self.host_port)
        self.assertIn("full container ID", str(raised.exception))
        self.assertEqual(len(docker.commands("docker", "stop")), 1)
        self.assertEqual(docker.containers, {})

    def test_cleanup_refuses_when_attempt_query_fails(self):
        docker = FakeDocker(self.host_port)
        docker.run_partial = True
        docker.ps_error = True
        docker.install(self)
        with self.assertRaises(service.ServiceError):
            service.ensure_service(self.env, self.paths, host_port=self.host_port)
        self.assertEqual(docker.commands("docker", "stop"), [])
        self.assertEqual(docker.commands("docker", "rm"), [])
        self.assertEqual(len(docker.containers), 1)

    def test_readiness_timeout_does_not_delete_replacement_container(self):
        docker = FakeDocker(self.host_port)
        docker.install(self)
        replacement_id = "d" * 64
        started_id = FULL_ID

        def replace_during_wait(*_args, **_kwargs):
            # Remove the started container and put another valid instance under the same name.
            docker.containers.pop(started_id, None)
            docker.names.pop(service.CONTAINER, None)
            docker.add(make_container(
                container_id=replacement_id, labels=base_labels(self.fingerprint, attempt="a" * 32),
                host_port=self.host_port,
            ))
            return False, "loading"

        with patch.object(service, "fetch_models", side_effect=replace_during_wait), \
                patch.object(service, "READY_POLL", 0.01):
            with self.assertRaises(service.ServiceError):
                service.ensure_service(self.env, self.paths, host_port=self.host_port, ready_timeout=0.05)
        self.assertEqual(docker.commands("docker", "stop"), [])
        self.assertEqual(docker.commands("docker", "rm"), [])
        self.assertIn(replacement_id, docker.containers)

    def test_name_replacement_after_readiness_removes_only_own_container(self):
        docker = FakeDocker(self.host_port)
        docker.install(self)
        replacement_id = "e" * 64
        started_id = FULL_ID

        def replace_before_verify(*_args, **_kwargs):
            container = docker.containers[started_id]
            docker.names.pop(service.CONTAINER, None)
            container["Name"] = "/step-router-messages-renamed"
            docker.add(make_container(
                container_id=replacement_id, labels=base_labels(self.fingerprint, attempt="b" * 32),
                host_port=self.host_port,
            ))
            return True, REQUIRED

        with patch.object(service, "fetch_models", side_effect=replace_before_verify):
            with self.assertRaises(service.ServiceError) as raised:
                service.ensure_service(self.env, self.paths, host_port=self.host_port)
        self.assertIn("does not match", str(raised.exception))
        stops = docker.commands("docker", "stop")
        self.assertEqual(stops, [["docker", "stop", started_id]])
        self.assertIn(replacement_id, docker.containers)
        self.assertNotIn(started_id, docker.containers)

    def test_keyboard_interrupt_during_readiness_cleans_own_container_with_code_130(self):
        docker = FakeDocker(self.host_port)
        docker.install(self)

        def interrupt(*_args, **_kwargs):
            raise KeyboardInterrupt()

        with patch.object(service, "fetch_models", side_effect=interrupt):
            with self.assertRaises(service.ServiceError) as raised:
                service.ensure_service(self.env, self.paths, host_port=self.host_port)
        self.assertEqual(raised.exception.code, 130)
        self.assertIn("interrupted", str(raised.exception).lower())
        self.assertEqual(docker.commands("docker", "stop"), [["docker", "stop", FULL_ID]])
        self.assertEqual(docker.commands("docker", "rm"), [["docker", "rm", FULL_ID]])

    def test_concurrent_start_requests_create_one_container(self):
        docker = FakeDocker(self.host_port)
        docker.install(self)
        results: list = []
        errors: list[BaseException] = []
        barrier = threading.Barrier(2)

        def fake_fetch(base_url, timeout=3.0):
            time.sleep(0.05)
            if docker.containers:
                return True, REQUIRED
            return False, "starting"

        def worker():
            try:
                barrier.wait(timeout=10)
                results.append(service.ensure_service(self.env, self.paths, host_port=self.host_port, ready_timeout=2))
            except BaseException as exc:  # pragma: no cover - asserted below
                errors.append(exc)

        with patch.object(service, "fetch_models", side_effect=fake_fetch):
            threads = [threading.Thread(target=worker) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        self.assertEqual(len(docker.commands("docker", "run")), 1)
        self.assertEqual({result.container_id for result in results}, {FULL_ID})


class StopServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.host_port = free_port()

    def test_stop_removes_validated_container_by_full_id(self):
        docker = FakeDocker(self.host_port)
        docker.add(make_container(labels=base_labels("f" * 64), host_port=self.host_port))
        docker.install(self)
        with redirect_stdout(io.StringIO()) as stdout:
            code = service.stop_service(host_port=self.host_port)
        self.assertEqual(code, 0)
        self.assertEqual(docker.commands("docker", "stop"), [["docker", "stop", FULL_ID]])
        self.assertEqual(docker.commands("docker", "rm"), [["docker", "rm", FULL_ID]])
        self.assertIn("stopped", stdout.getvalue())

    def test_stop_works_for_long_lived_container_without_attempt_label(self):
        docker = FakeDocker(self.host_port)
        docker.add(make_container(labels=base_labels("f" * 64, attempt=None), host_port=self.host_port))
        docker.install(self)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(service.stop_service(host_port=self.host_port), 0)
        self.assertEqual(docker.commands("docker", "stop"), [["docker", "stop", FULL_ID]])

    def test_stop_refuses_foreign_or_mismatched_container(self):
        cases = {
            "foreign-owner": make_container(labels=base_labels("f" * 64) | {router.OWNER_LABEL: "other"}, host_port=self.host_port),
            "legacy-no-labels": make_container(labels={}, host_port=self.host_port),
            "wrong-profile": make_container(labels=base_labels("f" * 64) | {service.PROFILE_LABEL: "openai"}, host_port=self.host_port),
            "wrong-port": make_container(labels=base_labels("f" * 64), host_port=self.host_port + 1),
            "wildcard-host-ip": make_container(labels=base_labels("f" * 64), host_port=self.host_port, host_ip=""),
            "wrong-image": make_container(labels=base_labels("f" * 64), host_port=self.host_port, image="other/image:latest"),
        }
        for name, container in cases.items():
            with self.subTest(case=name):
                docker = FakeDocker(self.host_port)
                docker.add(container)
                docker.install(self)
                with redirect_stderr(io.StringIO()) as stderr:
                    code = service.stop_service(host_port=self.host_port)
                self.assertEqual(code, 1)
                self.assertTrue(stderr.getvalue().strip())
                self.assertEqual(docker.commands("docker", "stop"), [])
                self.assertEqual(docker.commands("docker", "rm"), [])

    def test_stop_when_missing_is_a_noop(self):
        docker = FakeDocker(self.host_port)
        docker.install(self)
        with redirect_stdout(io.StringIO()) as stdout:
            code = service.stop_service(host_port=self.host_port)
        self.assertEqual(code, 0)
        self.assertIn("nothing to stop", stdout.getvalue())
        self.assertEqual(docker.commands("docker", "stop"), [])

    def test_stop_reports_docker_daemon_failure(self):
        docker = FakeDocker(self.host_port)
        docker.daemon_error = "Cannot connect to the Docker daemon"
        docker.install(self)
        with redirect_stderr(io.StringIO()) as stderr:
            code = service.stop_service(host_port=self.host_port)
        self.assertEqual(code, 1)
        self.assertIn("daemon", stderr.getvalue().lower())

    def test_stop_with_custom_endpoint_does_not_touch_docker(self):
        docker = FakeDocker(self.host_port)
        docker.add(make_container(labels=base_labels("f" * 64), host_port=self.host_port))
        docker.install(self)
        env = {
            "PATH": os.environ.get("PATH", ""),
            "STEP_ROUTER_HOME": str(self.tmp.name),
            "STEP_ROUTER_CODE_ENDPOINT": "http://127.0.0.1:19001/v1",
        }
        with redirect_stdout(io.StringIO()) as stdout:
            code = launcher.run_stop(env)
        self.assertEqual(code, 0)
        self.assertIn("does not manage a router container", stdout.getvalue())
        self.assertEqual(docker.calls, [])
        self.assertIn(FULL_ID, docker.containers)

    def test_stop_with_invalid_endpoint_override_is_a_usage_error(self):
        docker = FakeDocker(self.host_port)
        docker.install(self)
        env = {
            "PATH": os.environ.get("PATH", ""),
            "STEP_ROUTER_HOME": str(self.tmp.name),
            "STEP_ROUTER_CODE_ENDPOINT": "https://example.com/v1",
        }
        with redirect_stderr(io.StringIO()):
            code = launcher.run_stop(env)
        self.assertEqual(code, 2)
        self.assertEqual(docker.calls, [])


class ServiceHelperTests(unittest.TestCase):
    def test_custom_endpoint_override_skips_docker(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = step_code.product_paths(Path(tmp) / "home")
            with patch("step_router.router._docker", side_effect=AssertionError("docker must not be used")), \
                    patch.object(service, "fetch_models", return_value=(True, REQUIRED)):
                result = service.ensure_service({}, paths, endpoint_override="http://127.0.0.1:19001/v1")
        self.assertEqual(result.base_url, "http://127.0.0.1:19001/v1")
        self.assertIsNone(result.container_id)

    def test_custom_endpoint_override_requires_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = step_code.product_paths(Path(tmp) / "home")
            with patch("step_router.router._docker", side_effect=AssertionError("docker must not be used")), \
                    patch.object(service, "fetch_models", return_value=(True, {"step-router"})):
                with self.assertRaises(service.ServiceError) as raised:
                    service.ensure_service({}, paths, endpoint_override="http://127.0.0.1:19001/v1")
        self.assertIn("missing model aliases", str(raised.exception))

    def test_docker_command_supports_explicit_pull_policy(self):
        command = router.build_docker_command(Path("config/router.runtime.yaml"), pull="never")
        self.assertEqual(command[:5], ["docker", "run", "-d", "--pull", "never"])
        default = router.build_docker_command(Path("config/router.runtime.yaml"))
        self.assertNotIn("--pull", default)


class RestartAndSessionPreservationTests(unittest.TestCase):
    def test_router_restart_keeps_step_code_config_and_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = step_code.product_paths(root / "home")
            step_code.ensure_config(paths, "http://127.0.0.1:8899/v1")
            session_dir = step_code.session_dir_for_cwd(paths, root)
            session_dir.mkdir(parents=True)
            session = session_dir / "session.jsonl"
            session.write_text('{"type":"session"}\n', encoding="utf-8")
            config_before = paths.config_path.read_bytes()
            host_port = free_port()
            docker = FakeDocker(host_port)
            docker.add(make_container(
                labels=base_labels(service.config_fingerprint({}), attempt="c" * 32), host_port=host_port,
            ))
            docker.install(self)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(service.stop_service(host_port=host_port), 0)
            with patch.object(service, "fetch_models", return_value=(True, REQUIRED)):
                service.ensure_service({"STEP_PLAN_API_KEY": "sk-synthetic"}, paths, host_port=host_port)
            self.assertTrue(session.exists())
            self.assertEqual(session.read_text(encoding="utf-8"), '{"type":"session"}\n')
            self.assertEqual(paths.config_path.read_bytes(), config_before)

    def test_cli_exit_does_not_stop_the_router(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            project.mkdir()
            host_port = free_port()
            env = {
                "PATH": "",
                "STEP_ROUTER_HOME": str(root / "home"),
                "STEP_PLAN_API_KEY": "sk-synthetic",
                step_code.ENDPOINT_ENV: f"http://127.0.0.1:{host_port}/v1",
            }
            with patch.object(step_code, "ROOT", root / "repo"), \
                    patch.object(step_code, "find_step_cli", return_value="/fake/step.exe"), \
                    patch.object(service, "fetch_models", return_value=(True, REQUIRED)), \
                    patch.object(step_code, "run_step_cli", return_value=0), \
                    patch("step_router.router._docker", side_effect=AssertionError("no docker lifecycle in override mode")), \
                    contextlib.chdir(project):
                self.assertEqual(launcher.run_launch(launcher.parse_args([]), env), 0)


class ProductionEntryNoKeyTests(unittest.TestCase):
    """Production launcher entry without STEP_PLAN_API_KEY (Fake Docker)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.project = self.root / "project"
        self.project.mkdir()
        self.product = self.root / "home"
        self.paths = step_code.product_paths(self.product)
        self.host_port = service.HOST_PORT
        self.env = {
            "PATH": os.environ.get("PATH", ""),
            "STEP_ROUTER_HOME": str(self.product),
            "STEP_ROUTER_DISABLE_ENV_FILES": "1",
        }

    def run_entry(self, extra_args=(), *, env=None):
        captured = {}

        def fake_run(cli_path, args, cli_env, cwd):
            captured["args"] = args
            captured["env"] = cli_env
            return 0

        with patch.object(step_code, "ROOT", self.root / "repo"), \
                patch.object(step_code, "find_step_cli", return_value="/fake/step.exe"), \
                patch.object(step_code, "run_step_cli", side_effect=fake_run), \
                patch.object(service, "fetch_models", return_value=(True, REQUIRED)), \
                patch.object(service, "port_available", return_value=True), \
                contextlib.chdir(self.project), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()) as stderr:
            code = launcher.run_launch(launcher.parse_args(list(extra_args)), env or self.env)
        return code, stderr.getvalue(), captured

    def mock_env(self, *, api_key: str | None = None) -> dict[str, str]:
        env = dict(self.env)
        env.update({
            "STEP_PLAN_BASE_URL": "http://host.docker.internal:19080/step_plan/v1",
            "STEP_PLAN_PROTOCOL": "http",
            "STEP5_MODEL_ID": "mock-step-5",
            "STEP37_FLASH_MODEL_ID": "mock-flash",
        })
        if api_key is not None:
            env["STEP_PLAN_API_KEY"] = api_key
        return env

    def start_first_terminal(self, docker: FakeDocker) -> dict[str, str]:
        first_env = self.mock_env(api_key="validation-only")
        with patch.object(service, "fetch_models", return_value=(True, REQUIRED)), \
                patch.object(service, "port_available", return_value=True):
            result = service.ensure_service(first_env, self.paths, host_port=self.host_port)
        self.assertEqual(result.container_id, FULL_ID)
        self.assertEqual(len(docker.commands("docker", "run")), 1)
        docker.calls.clear()
        return first_env

    def test_existing_compatible_container_is_reused_without_key(self):
        docker = FakeDocker(self.host_port)
        docker.add(make_container(
            labels=base_labels(service.config_fingerprint({}), attempt="a" * 32), host_port=self.host_port,
        ))
        docker.install(self)
        code, stderr, captured = self.run_entry(["-p", "hello"])
        self.assertEqual(code, 0, stderr)
        self.assertEqual(docker.commands("docker", "run"), [])
        self.assertEqual(docker.commands("docker", "stop"), [])
        self.assertNotIn("STEP_PLAN_API_KEY", captured["env"])
        self.assertNotIn("starting Step Router", stderr)

    def test_missing_container_without_key_reports_credential_and_never_runs(self):
        docker = FakeDocker(self.host_port)
        docker.install(self)
        code, stderr, captured = self.run_entry([])
        self.assertEqual(code, 2)
        self.assertIn("STEP_PLAN_API_KEY", stderr)
        self.assertEqual(docker.commands("docker", "run"), [])
        self.assertEqual(captured, {})

    def test_incompatible_container_without_key_is_rejected_without_replacement(self):
        docker = FakeDocker(self.host_port)
        docker.add(make_container(
            labels=base_labels("0" * 64, attempt="b" * 32), host_port=self.host_port,
        ))
        docker.install(self)
        code, stderr, captured = self.run_entry([])
        self.assertEqual(code, 1)
        self.assertIn("different router configuration", stderr)
        self.assertEqual(docker.commands("docker", "run"), [])
        self.assertEqual(docker.commands("docker", "stop"), [])
        self.assertEqual(captured, {})

    def test_product_dotenv_cannot_supply_key_when_env_files_are_disabled(self):
        self.product.mkdir(parents=True, exist_ok=True)
        (self.product / ".env").write_text("STEP_PLAN_API_KEY=synthetic-product-key\n", encoding="utf-8")
        docker = FakeDocker(self.host_port)
        docker.install(self)
        code, stderr, captured = self.run_entry([])
        self.assertEqual(code, 2)
        self.assertIn("STEP_PLAN_API_KEY", stderr)
        self.assertEqual(docker.commands("docker", "run"), [])
        self.assertEqual(captured, {})

    def test_http_mock_container_is_reused_by_production_entry_without_key(self):
        docker = FakeDocker(self.host_port)
        docker.install(self)
        self.start_first_terminal(docker)
        (self.product / ".env").write_text("STEP_PLAN_API_KEY=synthetic-product-key\n", encoding="utf-8")
        repo = self.root / "repo"
        repo.mkdir()
        (repo / ".env").write_text("STEP_PLAN_API_KEY=synthetic-repo-key\n", encoding="utf-8")
        second_env = self.mock_env()
        self.assertNotIn("STEP_PLAN_API_KEY", second_env)

        code, stderr, captured = self.run_entry(["-p", "hello"], env=second_env)
        self.assertEqual(code, 0, stderr)
        self.assertEqual(docker.commands("docker", "run"), [])
        self.assertEqual(docker.commands("docker", "stop"), [])
        self.assertEqual(docker.commands("docker", "rm"), [])
        self.assertNotIn("STEP_PLAN_API_KEY", captured["env"])
        self.assertNotIn("validation-only", json.dumps(captured["env"]))

        stdout = io.StringIO()
        with patch.object(step_code, "ROOT", repo), \
                patch.object(step_code, "find_step_cli", return_value="/fake/step.exe"), \
                patch.object(step_code, "cli_version", return_value="0.1.3"), \
                patch.object(service, "fetch_models", return_value=(True, REQUIRED)), \
                patch.object(service, "port_available", return_value=True), \
                contextlib.redirect_stdout(stdout):
            doctor_code = launcher.run_doctor(second_env, True)
        self.assertEqual(doctor_code, 0, stdout.getvalue())
        self.assertTrue(json.loads(stdout.getvalue())["ready"])

    def test_http_mock_reuse_rejects_changed_endpoint_model_or_protocol(self):
        docker = FakeDocker(self.host_port)
        docker.install(self)
        self.start_first_terminal(docker)
        changes = (
            {"STEP_PLAN_BASE_URL": "http://host.docker.internal:19081/step_plan/v1"},
            {"STEP5_MODEL_ID": "different-step-5"},
            {"STEP_PLAN_PROTOCOL": "https"},
        )
        for change in changes:
            with self.subTest(change=change):
                env = self.mock_env() | change
                code, stderr, captured = self.run_entry([], env=env)
                self.assertNotEqual(code, 0, stderr)
                self.assertEqual(captured, {})
                self.assertEqual(docker.commands("docker", "run"), [])
                self.assertEqual(docker.commands("docker", "stop"), [])
                self.assertEqual(docker.commands("docker", "rm"), [])

    def test_http_mock_still_rejects_real_credential_for_new_container(self):
        docker = FakeDocker(self.host_port)
        docker.install(self)
        with patch.object(service, "port_available", return_value=True):
            with self.assertRaises(ValueError) as raised:
                service.ensure_service(
                    self.mock_env(api_key="real-looking-secret"), self.paths, host_port=self.host_port,
                )
        self.assertIn("Step Plan requires", str(raised.exception))
        self.assertEqual(docker.commands("docker", "run"), [])

    def test_http_mock_without_key_and_without_container_still_exits_two(self):
        docker = FakeDocker(self.host_port)
        docker.install(self)
        code, stderr, captured = self.run_entry([], env=self.mock_env())
        self.assertEqual(code, 2, stderr)
        self.assertIn("STEP_PLAN_API_KEY", stderr)
        self.assertEqual(captured, {})
        self.assertEqual(docker.commands("docker", "run"), [])


class AttemptCleanupOwnershipTests(unittest.TestCase):
    def test_cleanup_for_unknown_attempt_leaves_other_containers_untouched(self):
        docker = FakeDocker()
        docker.add(make_container(labels=base_labels("f" * 64, attempt="a" * 32)))
        docker.install(self)
        removed = service._remove_attempt_container("b" * 32, service.CONTAINER, docker.host_port)
        self.assertTrue(removed)
        self.assertEqual(docker.commands("docker", "stop"), [])
        self.assertEqual(docker.commands("docker", "rm"), [])
        self.assertEqual(len(docker.containers), 1)


if __name__ == "__main__":
    unittest.main()
