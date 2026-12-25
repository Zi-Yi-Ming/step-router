"""Explicit provenance for records verified with supplemental identity evidence."""

from __future__ import annotations

import copy
from typing import Any

DERIVED_RECORD_KIND = "derived_verified_record"


def _identity_equal(field: str, observed: Any, expected: Any) -> bool:
    if field == "model_id" and isinstance(observed, str) and isinstance(expected, str):
        return observed == expected or ("/" not in observed and observed == expected.rsplit("/", 1)[-1])
    return observed == expected


def _validate_identity(identity: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    conflicts = {
        field: {"expected": value, "observed": identity.get(field)}
        for field, value in expected.items()
        if not _identity_equal(field, identity.get(field), value)
    }
    return {
        "status": "conflict" if conflicts else "matched",
        "missing_fields": [],
        "conflicts": conflicts,
    }


def derive_verified_record(
    original: dict[str, Any],
    supplemental_identity: dict[str, Any],
    expected_identity: dict[str, Any],
    *,
    linkage: dict[str, Any] | None = None,
    source_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Return a marked derivative while preserving every original runtime field."""
    if original.get("record_kind") == DERIVED_RECORD_KIND:
        raise ValueError("original record is already a derived_verified_record")
    if not isinstance(supplemental_identity, dict):
        raise ValueError("supplemental identity must be an object")
    validation = _validate_identity(supplemental_identity, expected_identity)
    if validation["status"] != "matched":
        raise ValueError(f"supplemental identity mismatch: {validation['conflicts']}")
    hashes = dict(source_hashes or {})
    if not hashes:
        raise ValueError("source_hashes are required for a derived record")
    derived = copy.deepcopy(original)
    derived.update({
        "record_kind": DERIVED_RECORD_KIND,
        "original_runtime_observation": copy.deepcopy(original),
        "supplemental_identity_evidence": {
            "identity": copy.deepcopy(supplemental_identity),
            "source_hashes": hashes,
            "linkage": copy.deepcopy(linkage or {}),
        },
        "derived_verified_identity": copy.deepcopy(supplemental_identity),
        "derived_identity_validation": validation,
    })
    return derived


def validate_derived_record(
    record: dict[str, Any], expected_identity: dict[str, Any],
) -> dict[str, Any]:
    """Validate a marked derivative without treating supplement as runtime output."""
    if record.get("record_kind") != DERIVED_RECORD_KIND:
        raise ValueError("record_kind must be derived_verified_record")
    original = record.get("original_runtime_observation")
    if not isinstance(original, dict):
        raise ValueError("original_runtime_observation is required")
    for field, value in original.items():
        if record.get(field) != value:
            raise ValueError(f"derived record changed original runtime field: {field}")
    evidence = record.get("supplemental_identity_evidence")
    if not isinstance(evidence, dict) or not isinstance(evidence.get("identity"), dict):
        raise ValueError("supplemental_identity_evidence is required")
    if not isinstance(evidence.get("source_hashes"), dict) or not evidence["source_hashes"]:
        raise ValueError("supplemental source_hashes are required")
    identity = record.get("derived_verified_identity")
    if not isinstance(identity, dict):
        raise ValueError("derived_verified_identity is required")
    validation = _validate_identity(identity, expected_identity)
    if validation["status"] != "matched":
        raise ValueError(f"derived identity mismatch: {validation['conflicts']}")
    recorded = record.get("derived_identity_validation")
    if not isinstance(recorded, dict) or recorded.get("status") != "matched" or recorded.get("conflicts"):
        raise ValueError("derived_identity_validation must be matched")
    return validation
