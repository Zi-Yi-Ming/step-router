from __future__ import annotations

from typing import Any


def validate_identity(
    *,
    target: str,
    logical_model: str,
    requested_model: str,
    native_model: str,
    router_model: str,
    selected_model: str | None,
    selected_decision: str | None,
    response_model: str | None,
    response_path: str | None,
    expected_selected_model: str | None = None,
    expected_decision: str | None = None,
) -> dict[str, Any]:
    if target not in {"direct", "router"}:
        raise ValueError("target must be direct or router")
    errors: list[str] = []
    if target == "direct":
        if not response_model:
            return {"status": "unverifiable", "errors": ["missing response model"]}
        if response_model != requested_model:
            errors.append("response model does not match requested model")
    else:
        if not selected_model:
            errors.append("missing selected model")
        elif expected_selected_model and selected_model != expected_selected_model:
            errors.append("unexpected selected model")
        if not selected_decision:
            errors.append("missing selected decision")
        elif expected_decision and selected_decision != expected_decision:
            errors.append("unexpected selected decision")
        if not response_path:
            errors.append("missing response path")
        elif response_path != "upstream":
            errors.append("non-upstream response")
        if not response_model:
            errors.append("missing response model")
        else:
            accepted = {native_model, router_model, expected_selected_model}
            accepted.discard(None)
            if response_model not in accepted:
                errors.append("response model is not a verified alias")
    if errors:
        missing = any("missing" in error for error in errors)
        return {"status": "unverifiable" if missing and not any("unexpected" in error or "does not match" in error or "non-upstream" in error or "not a verified" in error for error in errors) else "mismatch", "errors": errors}
    return {"status": "verified", "errors": []}
