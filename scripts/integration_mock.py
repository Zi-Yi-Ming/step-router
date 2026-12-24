from __future__ import annotations

import json
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from step_router import cache, router, verify

OWNER_LABEL = "step_router.integration"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_http(url: str, timeout: float = 120) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(1)
    raise TimeoutError(url)


def main() -> int:
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        print("Docker daemon unavailable", file=sys.stderr)
        return 2
    run_id = uuid.uuid4().hex
    container_name = f"step-router-mock-{run_id[:12]}"
    mock_port = free_port()
    router_port = free_port()
    mock = None
    try:
        with tempfile.TemporaryDirectory(prefix="step-router-integration-") as tmp:
            temp = Path(tmp)
            config_dir = temp / "config"
            results_dir = temp / "results"
            config_dir.mkdir()
            results_dir.mkdir()
            mock_log = results_dir / "mock-requests.jsonl"
            mock = subprocess.Popen(
                [sys.executable, str(ROOT / "scripts" / "mock_step_plan.py"), "--port", str(mock_port), "--record", str(mock_log)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            wait_http(f"http://127.0.0.1:{mock_port}/health", 15)
            env = {
                "STEP_PLAN_BASE_URL": f"http://host.docker.internal:{mock_port}/step_plan/v1",
                "STEP_PLAN_PROTOCOL": "http",
                "STEP_PLAN_API_KEY": "validation-only",
                "STEPTHESIS_ROUTER_BASE_URL": f"http://127.0.0.1:{router_port}/v1",
            }
            if router.start_router(
                env,
                container_name,
                config_dir=config_dir,
                template_path=ROOT / "config" / "router.yaml",
                host_port=router_port,
                labels={OWNER_LABEL: run_id},
            ) != 0:
                return 1
            wait_http(f"http://127.0.0.1:{router_port}/v1/models", 120)
            with urlopen(f"http://127.0.0.1:{router_port}/v1/models", timeout=5) as response:
                models = {item["id"] for item in json.load(response)["data"]}
            expected = {"step-router-v2", "stepthesis/step5", "stepthesis/step37-flash"}
            if not expected.issubset(models):
                raise AssertionError(f"missing models: {expected - models}")
            direct_env = {
                **env,
                "STEP_PLAN_BASE_URL": f"http://127.0.0.1:{mock_port}/step_plan/v1",
            }
            report = verify.run_verification(
                direct_env, results_dir / "mock-connectivity.json",
                mode="both", selected="both", stream=True,
            )
            if not report["summary"]["passed"]:
                raise AssertionError("mock connectivity verification failed")
            requests = [json.loads(line) for line in mock_log.read_text(encoding="utf-8").splitlines()]
            if not requests or any(row["path"] != "/step_plan/v1/chat/completions" for row in requests):
                raise AssertionError("Step Plan path was not preserved")
            if not all(row["authorization_present"] for row in requests):
                raise AssertionError("Authorization header missing")
            if {row["model"] for row in requests} != {"step-5", "step-3.7-flash"}:
                raise AssertionError("both models were not forwarded")
            cache_result = cache.run_experiment(
                {}, results_dir / "mock-cache", context_tokens=128, mock=True,
                run_id="integration-" + run_id[:8],
            )
            if cache_result["status"] != "completed_mock":
                raise AssertionError("mock cache run failed")
            print(json.dumps({
                "status": "passed",
                "run_id": run_id,
                "container": container_name,
                "router_image": router.IMAGE,
                "models": sorted(expected),
                "mock_requests": len(requests),
                "connectivity": report["summary"],
                "cache_requests": cache_result["attempted"],
            }, indent=2))
            return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": type(exc).__name__, "detail": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    finally:
        router.cleanup_owned_container(container_name, OWNER_LABEL, run_id)
        if mock is not None:
            mock.terminate()
            try:
                mock.wait(timeout=10)
            except subprocess.TimeoutExpired:
                mock.kill()


if __name__ == "__main__":
    raise SystemExit(main())
