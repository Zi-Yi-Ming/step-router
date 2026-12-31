from __future__ import annotations

import re
from typing import Mapping
from urllib.parse import urlsplit

DEFAULT_STEP_PLAN_BASE_URL = "https://api.stepfun.com/step_plan/v1"
DEFAULT_ROUTER_BASE_URL = "http://127.0.0.1:8899/v1"
DIRECT_PATH = "/step_plan/v1/chat/completions"
ROUTER_PATH = "/v1/chat/completions"

MODEL_SPECS = {
    "step5": {
        "model_id": "step-5",
        "id_env": "STEP5_MODEL_ID",
        "router_model": "stepthesis/step5",
        "selected_model": "step5",
        "decision": "step5-static",
        "reasoning_efforts": ("low", "medium", "high", "xhigh", "max"),
    },
    "step37-flash": {
        "model_id": "step-3.7-flash",
        "id_env": "STEP37_FLASH_MODEL_ID",
        "router_model": "stepthesis/step37-flash",
        "selected_model": "step37-flash",
        "decision": "flash-static",
        "reasoning_efforts": ("low", "medium", "high"),
    },
}


def chat_url(base_url: str) -> str:
    raw = base_url.rstrip("/")
    return raw if raw.endswith("/chat/completions") else raw + "/chat/completions"


def step_plan_base_url(env: Mapping[str, str], *, allow_local_mock_without_key: bool = False) -> str:
    raw = env.get("STEP_PLAN_BASE_URL", DEFAULT_STEP_PLAN_BASE_URL).strip().rstrip("/")
    if raw == DEFAULT_STEP_PLAN_BASE_URL:
        return raw
    # Only the local integration harness uses HTTP, with a dummy value.
    api_key = resolve_api_key(env)
    mock_key_allowed = api_key == "validation-only" or (allow_local_mock_without_key and not api_key)
    if mock_key_allowed and re.fullmatch(
        r"http://(?:127[.]0[.]0[.]1|host[.]docker[.]internal):[1-9][0-9]{0,4}/step_plan/v1",
        raw,
    ):
        return raw
    raise ValueError("Step Plan requires " + DEFAULT_STEP_PLAN_BASE_URL)


def resolve_api_key(env: Mapping[str, str]) -> str:
    return env.get("STEP_PLAN_API_KEY", "").strip()


def validate_router_base_url(url: str) -> str:
    value = url.strip().rstrip("/")
    if not re.fullmatch(r"https?://(?:127[.]0[.]0[.]1|localhost|\[::1\])(?::[0-9]{1,5})?/v1", value):
        raise ValueError("Expected a loopback router endpoint ending in /v1")
    if urlsplit(value).port == 0:
        raise ValueError("Invalid router port")
    return value


def router_base_url(env: Mapping[str, str]) -> str:
    url = env.get("STEPTHESIS_ROUTER_BASE_URL", env.get("STEP_ROUTER_BASE_URL", DEFAULT_ROUTER_BASE_URL))
    return validate_router_base_url(url)


def selected_model_keys(selected: str) -> list[str]:
    if selected == "both":
        return list(MODEL_SPECS)
    if selected in MODEL_SPECS:
        return [selected]
    raise ValueError("selected must be both, step5, or step37-flash")


def native_model_id(env: Mapping[str, str], key: str) -> str:
    spec = MODEL_SPECS[key]
    value = env.get(spec["id_env"], spec["model_id"]).strip() or spec["model_id"]
    if not re.fullmatch(r"[A-Za-z0-9_.:/-]+", value):
        raise ValueError("Invalid provider model ID")
    return value
