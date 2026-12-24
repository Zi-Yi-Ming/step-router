from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from step_router import cache, router, verify

CONTAINER = "step-router-mock"
MOCK_PORT = 18080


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
    if subprocess.run(["docker", "inspect", CONTAINER], capture_output=True).returncode == 0:
        router.stop_router(CONTAINER)
    mock_log = ROOT / "results" / "mock-requests.jsonl"
    mock = subprocess.Popen(
        [sys.executable, str(ROOT / "scripts" / "mock_step_plan.py"), "--port", str(MOCK_PORT), "--record", str(mock_log)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        wait_http(f"http://127.0.0.1:{MOCK_PORT}/health", 15)
        env = {
            "STEP_PLAN_BASE_URL": f"http://host.docker.internal:{MOCK_PORT}/step_plan/v1",
            "STEP_PLAN_PROTOCOL": "http",
            "STEP_PLAN_API_KEY": "validation-only",
            "STEPTHESIS_ROUTER_BASE_URL": "http://127.0.0.1:8899/v1",
        }
        if router.start_router(env, CONTAINER) != 0:
            return 1
        wait_http("http://127.0.0.1:8899/v1/models", 120)
        with urlopen("http://127.0.0.1:8899/v1/models", timeout=5) as response:
            models = {item["id"] for item in json.load(response)["data"]}
        expected = {"step-router-v2", "stepthesis/step5", "stepthesis/step37-flash"}
        if not expected.issubset(models):
            raise AssertionError(f"missing models: {expected - models}")
        direct_env = {
            **env,
            "STEP_PLAN_BASE_URL": f"http://127.0.0.1:{MOCK_PORT}/step_plan/v1",
        }
        report = verify.run_verification(
            direct_env, ROOT / "results" / "mock-connectivity.json",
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
            {}, ROOT / "results" / "mock-cache", context_tokens=128, mock=True, run_id="integration-" + uuid.uuid4().hex[:8],
        )
        if cache_result["status"] != "completed_mock":
            raise AssertionError("mock cache run failed")
        print(json.dumps({
            "status": "passed",
            "router_image": router.IMAGE,
            "models": sorted(expected),
            "mock_requests": len(requests),
            "connectivity": report["summary"],
            "cache_requests": cache_result["requests"],
        }, indent=2))
        return 0
    finally:
        subprocess.run(["docker", "stop", CONTAINER], capture_output=True)
        subprocess.run(["docker", "rm", CONTAINER], capture_output=True)
        mock.terminate()
        try:
            mock.wait(timeout=10)
        except subprocess.TimeoutExpired:
            mock.kill()
        (ROOT / "config" / "router.runtime.yaml").unlink(missing_ok=True)
        (ROOT / "config" / "router-runtime.json").unlink(missing_ok=True)
        shutil.rmtree(ROOT / "config" / ".vllm-sr", ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
