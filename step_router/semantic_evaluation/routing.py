"""Offline routing policies for semantic evaluation.

R2 is deliberately limited to supplied native-router observations.  This module
contains no native-router client and no heuristic substitute for R2.
"""

from __future__ import annotations

import math
from typing import Any


STEP = "step-5"
FLASH = "step-3.7-flash"
MODELS = (STEP, FLASH)
DIFFICULTIES = ("easy", "medium", "hard")
STRATEGIES = ("R0", "R1", "R2", "R3", "R4")
STATUSES = ("ok", "unavailable", "timeout", "error", "not_executed")
HYBRID_MODES = ("protect_only", "rule_simple_review", "protect_else_semantic")


class EvaluationError(ValueError):
    """Raised when an evaluation input or configuration is invalid."""


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_threshold(value: Any) -> float:
    if not is_number(value) or not 0.0 <= float(value) <= 1.0:
        raise EvaluationError("confidence_threshold must be a finite number in [0, 1]")
    return float(value)


def _latency(record: dict[str, Any]) -> float | None:
    value = record.get("latency_ms")
    if value is None:
        return None
    if not is_number(value) or float(value) < 0:
        return None
    return float(value)


def _status(record: dict[str, Any]) -> str:
    value = record.get("status")
    return value if value in ("ok", "unavailable", "timeout", "error") else "error"


def _base_prediction(case: dict[str, Any], strategy: str) -> dict[str, Any]:
    metadata_fields = (
        "id", "family_id", "language", "category", "difficulty", "preferred_model",
        "acceptable_models", "requires_history", "active_tool_loop", "split", "tags",
        "explicit_model", "source",
    )
    return {
        "case": {key: case[key] for key in metadata_fields},
        "strategy": strategy,
        "provenance": "offline_policy",
        "selected_model": None,
        "decision": None,
        "semantic_difficulty": None,
        "semantic_confidence": None,
        "difficulty_role": "none",
        "status": "ok",
        "latency_ms": None,
        "reason": "",
    }


def _failure(row: dict[str, Any], record: dict[str, Any], reason: str) -> dict[str, Any]:
    status = _status(record)
    row["status"] = status if status != "ok" else "error"
    row["latency_ms"] = _latency(record)
    row["reason"] = reason
    error = record.get("error")
    if error:
        row["error"] = error
    return row


def _native_observation(record: dict[str, Any]) -> tuple[str | None, str | None]:
    status = _status(record)
    if status != "ok":
        return status, None
    if record.get("selected_model") not in MODELS:
        return "error", None
    if not isinstance(record.get("selected_decision"), str) or not record["selected_decision"].strip():
        return "error", None
    if not isinstance(record.get("source"), str) or not record["source"].strip():
        return "error", None
    return "ok", record["selected_model"]


def _semantic_observation(record: dict[str, Any]) -> tuple[str, str | None, float | None]:
    status = _status(record)
    difficulty = record.get("difficulty")
    confidence = record.get("confidence")
    if status == "ok" and difficulty not in DIFFICULTIES:
        return "error", None, None
    if confidence is not None and (not is_number(confidence) or not 0 <= float(confidence) <= 1):
        return "error", None, None
    return (
        status,
        difficulty if difficulty in DIFFICULTIES else None,
        float(confidence) if is_number(confidence) else None,
    )


def _semantic_model(difficulty: str) -> str:
    return FLASH if difficulty == "easy" else STEP


def _is_flash_simple(record: dict[str, Any]) -> bool:
    if record.get("selected_model") != FLASH:
        return False
    value = record.get("selected_decision")
    if not isinstance(value, str):
        return False
    normalized = value.strip().lower().replace("_", "-").replace(" ", "-")
    return normalized in {"flash-simple", "simple", "flash"}


def _protection(case: dict[str, Any]) -> tuple[bool, str | None]:
    if case.get("explicit_model") is not None:
        return True, "explicit_model"
    if case.get("requires_history"):
        return True, "requires_history"
    if case.get("active_tool_loop"):
        return True, "active_tool_loop"
    return False, None


def route_case(
    case: dict[str, Any],
    strategy: str,
    *,
    decision: dict[str, Any] | None = None,
    native: dict[str, Any] | None = None,
    hybrid_mode: str = "protect_only",
    confidence_threshold: float = 0.8,
) -> dict[str, Any]:
    """Route one validated case using only fixed policy or supplied observations."""
    if strategy not in STRATEGIES:
        raise EvaluationError(f"unknown strategy: {strategy}")
    if hybrid_mode not in HYBRID_MODES:
        raise EvaluationError(f"unknown hybrid mode: {hybrid_mode}")
    threshold = validate_threshold(confidence_threshold)
    row = _base_prediction(case, strategy)

    if strategy == "R0":
        row.update(selected_model=STEP, reason="fixed_policy_always_step5")
        return row
    if strategy == "R1":
        row.update(selected_model=FLASH, reason="fixed_policy_always_flash")
        return row
    if strategy == "R2":
        row["difficulty_role"] = "none"
        if native is None:
            row.update(status="unavailable", provenance="native_router_jsonl_not_supplied",
                       reason="missing_native_router_observation")
            return row
        row["decision"] = native
        row["latency_ms"] = _latency(native)
        row["provenance"] = "native_router_jsonl"
        status, model = _native_observation(native)
        if status != "ok":
            return _failure(row, native, "native_router_observation_not_ok_or_invalid")
        row["selected_model"] = model
        row["reason"] = "supplied_native_router_selection"
        return row

    if decision is None:
        row.update(status="unavailable", provenance="semantic_decision_jsonl_not_supplied",
                   reason="missing_semantic_decision")
        return row
    row["decision"] = decision
    row["latency_ms"] = _latency(decision)
    row["provenance"] = "semantic_decision_jsonl"
    status, difficulty, confidence = _semantic_observation(decision)
    row["semantic_difficulty"] = difficulty
    row["semantic_confidence"] = confidence
    if status != "ok":
        return _failure(row, decision, "semantic_decision_not_ok_or_invalid")

    if strategy == "R3":
        row["difficulty_role"] = "classifier"
        row["selected_model"] = _semantic_model(difficulty)
        row["reason"] = "semantic_difficulty_mapping"
        return row

    row["difficulty_role"] = "diagnostic"
    protected, protection_reason = _protection(case)
    row["protection"] = {"protected": protected, "reason": protection_reason}
    if hybrid_mode == "rule_simple_review":
        if native is None:
            row.update(status="unavailable", provenance="native_router_jsonl_not_supplied",
                       reason="missing_native_router_observation_for_hybrid_review")
            return row
        row["native_observation"] = native
        native_status, _ = _native_observation(native)
        if native_status != "ok":
            row["status"] = native_status
            row["reason"] = "native_router_observation_not_ok_or_invalid"
            if native.get("error"):
                row["error"] = native["error"]
            return row
        if protected:
            row.update(selected_model=case["explicit_model"] or STEP,
                       provenance="protection_rule", reason=f"protected_{protection_reason}")
            return row
        if _is_flash_simple(native):
            keep_flash = difficulty == "easy" and confidence is not None and confidence >= threshold
            row.update(
                selected_model=FLASH if keep_flash else STEP,
                provenance="hybrid_native_review_semantic_decision",
                reason="native_flash_simple_confirmed" if keep_flash else "native_flash_simple_not_confirmed",
            )
            return row
        row.update(selected_model=STEP, provenance="hybrid_native_review_semantic_decision",
                   reason="native_decision_not_flash_simple")
        return row

    if protected:
        row.update(selected_model=case["explicit_model"] or STEP,
                   provenance="protection_rule", reason=f"protected_{protection_reason}")
        return row
    row.update(selected_model=_semantic_model(difficulty), provenance="semantic_decision_jsonl",
               reason="semantic_difficulty_mapping")
    return row
