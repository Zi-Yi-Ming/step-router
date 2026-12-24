from __future__ import annotations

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
    },
    "step37-flash": {
        "model_id": "step-3.7-flash",
        "id_env": "STEP37_FLASH_MODEL_ID",
        "router_model": "stepthesis/step37-flash",
        "selected_model": "step37-flash",
        "decision": "flash-static",
    },
}


def chat_url(base_url: str) -> str:
    raw = base_url.rstrip("/")
    return raw if raw.endswith("/chat/completions") else raw + "/chat/completions"


def step_plan_base_url(env: Mapping[str, str]) -> str:
    raw = env.get("STEP_PLAN_BASE_URL", DEFAULT_STEP_PLAN_BASE_URL).strip().rstrip("/")
    parsed = urlsplit(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("STEP_PLAN_BASE_URL must be an absolute http(s) URL")
    if parsed.username or parsed.password:
        raise ValueError("STEP_PLAN_BASE_URL must not contain user information")
    if parsed.hostname == "api.stepfun.com" and parsed.path != "/step_plan/v1":
        raise ValueError("Step Plan requests must use /step_plan/v1; paid API paths are rejected")
    return raw


def resolve_api_key(env: Mapping[str, str]) -> str:
    return env.get("STEP_PLAN_API_KEY", "").strip() or env.get("STEPTHESIS_API_KEY", "").strip()


def selected_model_keys(selected: str) -> list[str]:
    if selected == "both":
        return list(MODEL_SPECS)
    if selected in MODEL_SPECS:
        return [selected]
    raise ValueError("selected must be both, step5, or step37-flash")


def native_model_id(env: Mapping[str, str], key: str) -> str:
    spec = MODEL_SPECS[key]
    return env.get(spec["id_env"], spec["model_id"]).strip() or spec["model_id"]
