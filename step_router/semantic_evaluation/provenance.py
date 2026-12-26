"""Explicit provenance for records verified with supplemental identity evidence."""

from __future__ import annotations

import copy
import math
from typing import Any

DERIVED_RECORD_KIND = "derived_verified_record"
SOURCE_HASH_FIELDS = ("raw", "identity_card", "supplemental")
LINKAGE_FIELDS = (
    "case_id", "repeat_index", "supplemental_quality_case_id",
    "supplemental_quality_repeat_index", "matched_fields",
)
MATCH_FIELDS = (
    "model_sha256", "prompt_hash", "input_view", "question_profile",
    "difficulty", "confidence", "probabilities", "input_tokens",
)
REPEAT_LINK_FIELDS = ("model_sha256", "prompt_hash", "input_view", "question_profile")
DIFFICULTIES = ("easy", "medium", "hard")


def identity_values_equal(field: str, observed: Any, expected: Any) -> bool:
    if field == "model_id" and isinstance(observed, str) and isinstance(expected, str):
        return observed == expected or ("/" not in observed and observed == expected.rsplit("/", 1)[-1])
    return observed == expected


def _identity_equal(field: str, observed: Any, expected: Any) -> bool:
    return identity_values_equal(field, observed, expected)


def _missing(value: Any) -> bool:
    return value is None or value == ""


def _validate_sha256(value: Any, context: str) -> str:
    if (not isinstance(value, str) or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)):
        raise ValueError(f"{context}: expected a lowercase SHA-256 hex digest")
    return value


def validate_source_hashes(
    source_hashes: Any, *, required_fields: tuple[str, ...] = SOURCE_HASH_FIELDS,
) -> dict[str, str]:
    if not isinstance(source_hashes, dict):
        raise ValueError("source_hashes are required for a derived record")
    if not ("raw" in source_hashes or "original" in source_hashes):
        raise ValueError("source_hashes require raw or original")
    for field in required_fields:
        if field not in source_hashes:
            raise ValueError(f"source_hashes missing required field: {field}")
    for field, value in source_hashes.items():
        if not isinstance(field, str) or not field:
            raise ValueError("source_hashes field names must be non-empty strings")
        _validate_sha256(value, f"source_hashes.{field}")
    return dict(source_hashes)


def _required(record: dict[str, Any], field: str, context: str) -> Any:
    if field not in record or _missing(record[field]):
        raise ValueError(f"{context}: missing required field {field}")
    return record[field]


def _validate_expected_identity(expected: dict[str, Any]) -> None:
    for field in ("model_id", "revision", "model_sha256"):
        _required(expected, field, "expected identity")
    _validate_sha256(expected["model_sha256"], "expected identity.model_sha256")
    if expected.get("manifest_sha256") is not None:
        _validate_sha256(expected["manifest_sha256"], "expected identity.manifest_sha256")


def _validate_identity_fields(
    observation: dict[str, Any], expected: dict[str, Any], context: str, *, supplemental: bool,
) -> None:
    _validate_expected_identity(expected)
    for field in ("model_id", "revision", "model_sha256", "manifest_sha256"):
        if field not in expected:
            continue
        observed = observation.get(field)
        required = field in ("model_id", "model_sha256") or (supplemental and field == "revision")
        if required:
            _required(observation, field, context)
        elif _missing(observed):
            continue
        if field in ("model_sha256", "manifest_sha256") and observed is not None:
            _validate_sha256(observed, f"{context}.{field}")
        if not _identity_equal(field, observed, expected[field]):
            raise ValueError(f"{context}.{field} mismatch")


def _validate_prediction(record: dict[str, Any], context: str) -> None:
    for field in ("prompt_hash", "input_view", "question_profile", "difficulty",
                  "confidence", "probabilities", "input_tokens"):
        _required(record, field, context)
    _validate_sha256(record["prompt_hash"], f"{context}.prompt_hash")
    for field in ("input_view", "question_profile"):
        if not isinstance(record[field], str) or not record[field].strip():
            raise ValueError(f"{context}.{field} must be a non-empty string")
    if record["difficulty"] not in DIFFICULTIES:
        raise ValueError(f"{context}.difficulty is invalid")
    confidence = record["confidence"]
    if (not isinstance(confidence, (int, float)) or isinstance(confidence, bool)
            or not math.isfinite(confidence) or not 0 <= confidence <= 1):
        raise ValueError(f"{context}.confidence must be a finite number in [0, 1]")
    probabilities = record["probabilities"]
    if not isinstance(probabilities, dict) or set(probabilities) != set(DIFFICULTIES):
        raise ValueError(f"{context}.probabilities must contain easy, medium, and hard")
    for difficulty, value in probabilities.items():
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError(f"{context}.probabilities.{difficulty} is invalid")
    if not math.isclose(sum(probabilities.values()), 1.0, abs_tol=1e-6):
        raise ValueError(f"{context}.probabilities must sum to 1")
    if type(record["input_tokens"]) is not int or record["input_tokens"] < 0:
        raise ValueError(f"{context}.input_tokens must be a non-negative integer")


def _validate_observation(
    record: Any, expected_identity: dict[str, Any], context: str, *, supplemental: bool,
) -> None:
    if not isinstance(record, dict):
        raise ValueError(f"{context} must be an object")
    if _required(record, "status", context) != "ok":
        raise ValueError(f"{context}.status must be ok")
    case_id = _required(record, "id", context)
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError(f"{context}.id must be a non-empty string")
    repeat_index = _required(record, "repeat_index", context)
    if type(repeat_index) is not int or repeat_index < 0:
        raise ValueError(f"{context}.repeat_index must be a non-negative integer")
    if supplemental and repeat_index != 0:
        raise ValueError(f"{context}.repeat_index must be 0")
    _validate_identity_fields(record, expected_identity, context, supplemental=supplemental)
    _validate_prediction(record, context)


def _validate_nested_identity_sources(
    record: dict[str, Any], expected_identity: dict[str, Any], context: str,
) -> None:
    for source_name in ("expected_model_identity", "observed_model_identity", "runtime_meta"):
        source = record.get(source_name)
        if source is None:
            continue
        if not isinstance(source, dict):
            raise ValueError(f"{context}.{source_name} must be an object")
        for field, expected in expected_identity.items():
            observed = source.get(field)
            if observed not in (None, "") and not _identity_equal(field, observed, expected):
                raise ValueError(f"{context}.{source_name}.{field} mismatch")
    sources = record.get("model_id_sources")
    if sources is not None:
        if not isinstance(sources, dict):
            raise ValueError(f"{context}.model_id_sources must be an object")
        for source_name, observed in sources.items():
            if observed in (None, ""):
                continue
            expected = expected_identity.get("model_id")
            if expected is not None and not _identity_equal("model_id", observed, expected):
                raise ValueError(f"{context}.model_id_sources.{source_name} mismatch")
    validation = record.get("identity_validation")
    if validation is not None:
        if not isinstance(validation, dict):
            raise ValueError(f"{context}.identity_validation must be an object")
        if validation.get("status") == "conflict" or validation.get("conflicts"):
            raise ValueError(f"{context}.identity_validation conflict")


def validate_observation_identity(
    record: Any, expected_identity: dict[str, Any], context: str,
    *, expected_decision: dict[str, Any] | None = None,
    expected_prompt_hashes: set[str] | None = None,
) -> None:
    """Validate a non-derived observation against a fixed model and decision profile."""
    if not isinstance(record, dict):
        raise ValueError(f"{context} must be an object")
    _validate_identity_fields(record, expected_identity, context, supplemental=True)
    _validate_nested_identity_sources(record, expected_identity, context)
    for field, expected in (expected_decision or {}).items():
        if record.get(field) != expected:
            raise ValueError(f"{context} {field} mismatch")
    if expected_prompt_hashes is not None:
        prompt_hash = _validate_sha256(record.get("prompt_hash"), f"{context}.prompt_hash")
        if prompt_hash not in expected_prompt_hashes:
            raise ValueError(f"{context} prompt_hash mismatch")


def validate_supplemental_record(
    original: dict[str, Any], supplemental: dict[str, Any], expected_identity: dict[str, Any],
    *, expected_case_id: str | None = None, expected_repeat_index: int | None = None,
    expected_decision: dict[str, Any] | None = None,
    expected_prompt_hashes: set[str] | None = None,
) -> None:
    """Cross-check a quality supplement without amending the runtime observation."""
    _validate_observation(original, expected_identity, "raw observation", supplemental=False)
    _validate_observation(supplemental, expected_identity, "supplemental observation", supplemental=True)
    _validate_nested_identity_sources(supplemental, expected_identity, "supplemental observation")
    if original["id"] != supplemental["id"]:
        raise ValueError("supplemental case_id mismatch")
    if expected_case_id is not None and original["id"] != expected_case_id:
        raise ValueError("raw observation case_id mismatch")
    if expected_repeat_index is not None and original["repeat_index"] != expected_repeat_index:
        raise ValueError("raw observation repeat_index mismatch")
    for field in ("model_sha256", "prompt_hash", "input_view", "question_profile"):
        if original[field] != supplemental[field]:
            raise ValueError(f"supplemental {field} mismatch")
    if original["repeat_index"] == 0:
        for field in MATCH_FIELDS:
            if original[field] != supplemental[field]:
                raise ValueError(f"supplemental {field} mismatch")
    for label, record in (("raw observation", original), ("supplemental observation", supplemental)):
        for field, expected in (expected_decision or {}).items():
            if record.get(field) != expected:
                raise ValueError(f"{label} {field} mismatch")
        if expected_prompt_hashes is not None and record["prompt_hash"] not in expected_prompt_hashes:
            raise ValueError(f"{label} prompt_hash mismatch")


def _validate_linkage(
    linkage: Any, original: dict[str, Any], *, expected_case_id: str | None = None,
    expected_repeat_index: int | None = None,
) -> None:
    if not isinstance(linkage, dict):
        raise ValueError("supplemental linkage is required")
    for field in LINKAGE_FIELDS:
        _required(linkage, field, "supplemental linkage")
    if linkage["case_id"] != original.get("id"):
        raise ValueError("supplemental linkage case_id mismatch")
    if linkage["repeat_index"] != original.get("repeat_index"):
        raise ValueError("supplemental linkage repeat_index mismatch")
    if linkage["supplemental_quality_case_id"] != original.get("id"):
        raise ValueError("supplemental linkage supplemental_quality_case_id mismatch")
    if type(linkage["supplemental_quality_repeat_index"]) is not int or linkage["supplemental_quality_repeat_index"] != 0:
        raise ValueError("supplemental linkage supplemental_quality_repeat_index must be 0")
    matched_fields = linkage["matched_fields"]
    if (not isinstance(matched_fields, list)
            or any(field not in MATCH_FIELDS for field in matched_fields)
            or len(set(matched_fields)) != len(matched_fields)):
        raise ValueError("supplemental linkage matched_fields is invalid")
    required_match_fields = MATCH_FIELDS if original.get("repeat_index") == 0 else REPEAT_LINK_FIELDS
    if any(field not in matched_fields for field in required_match_fields):
        raise ValueError("supplemental linkage matched_fields is incomplete")
    if expected_case_id is not None and linkage["case_id"] != expected_case_id:
        raise ValueError("supplemental linkage case_id mismatch")
    if expected_repeat_index is not None and linkage["repeat_index"] != expected_repeat_index:
        raise ValueError("supplemental linkage repeat_index mismatch")


def _validate_identity(identity: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    _validate_expected_identity(expected)
    missing_fields = []
    conflicts = {}
    for field, value in expected.items():
        observed = identity.get(field)
        if _missing(observed) and not (field == "manifest_sha256" and value is None):
            missing_fields.append(field)
        elif not _identity_equal(field, observed, value):
            conflicts[field] = {"expected": value, "observed": observed}
    return {
        "status": "conflict" if conflicts else "missing" if missing_fields else "matched",
        "missing_fields": missing_fields,
        "conflicts": conflicts,
    }


def derive_verified_record(
    original: dict[str, Any],
    supplemental_identity: dict[str, Any],
    expected_identity: dict[str, Any],
    *,
    linkage: dict[str, Any] | None = None,
    source_hashes: dict[str, str] | None = None,
    supplemental_observation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a marked derivative while preserving every original runtime field."""
    if not isinstance(original, dict):
        raise ValueError("original record must be an object")
    if original.get("record_kind") == DERIVED_RECORD_KIND:
        raise ValueError("original record is already a derived_verified_record")
    if not isinstance(supplemental_identity, dict):
        raise ValueError("supplemental identity must be an object")
    validation = _validate_identity(supplemental_identity, expected_identity)
    if validation["status"] != "matched":
        raise ValueError(
            f"supplemental identity mismatch: missing_fields={validation['missing_fields']}, "
            f"conflicts={validation['conflicts']}"
        )
    hashes = validate_source_hashes(source_hashes, required_fields=SOURCE_HASH_FIELDS)
    if not isinstance(supplemental_observation, dict):
        raise ValueError("supplemental observation is required")
    _validate_observation(original, expected_identity, "raw observation", supplemental=False)
    _validate_nested_identity_sources(original, expected_identity, "raw observation")
    _validate_linkage(linkage, original)
    validate_supplemental_record(original, supplemental_observation, expected_identity)
    derived = copy.deepcopy(original)
    derived.update({
        "record_kind": DERIVED_RECORD_KIND,
        "original_runtime_observation": copy.deepcopy(original),
        "supplemental_identity_evidence": {
            "evidence_version": 2,
            "identity": copy.deepcopy(supplemental_identity),
            "source_hashes": hashes,
            "linkage": copy.deepcopy(linkage or {}),
            "supplemental_observation": copy.deepcopy(supplemental_observation),
        },
        "derived_verified_identity": copy.deepcopy(supplemental_identity),
        "derived_identity_validation": validation,
    })
    return derived


def validate_derived_record(
    record: dict[str, Any], expected_identity: dict[str, Any], *,
    expected_case_id: str | None = None, expected_repeat_index: int | None = None,
    expected_decision: dict[str, Any] | None = None,
    expected_prompt_hashes: set[str] | None = None,
) -> dict[str, Any]:
    """Validate a marked derivative without treating supplement as runtime output."""
    if not isinstance(record, dict):
        raise ValueError("derived record must be an object")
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
    evidence_version = evidence.get("evidence_version")
    supplemental_observation = evidence.get("supplemental_observation")
    if evidence_version == 2:
        if not isinstance(supplemental_observation, dict):
            raise ValueError("supplemental observation is required for evidence_version 2")
        validate_source_hashes(evidence.get("source_hashes"), required_fields=SOURCE_HASH_FIELDS)
    elif evidence_version is None and "supplemental_observation" not in evidence:
        validate_source_hashes(evidence.get("source_hashes"), required_fields=SOURCE_HASH_FIELDS)
    else:
        raise ValueError("supplemental identity evidence version is invalid")
    _validate_linkage(
        evidence.get("linkage"), original,
        expected_case_id=expected_case_id, expected_repeat_index=expected_repeat_index,
    )
    _validate_observation(original, expected_identity, "raw observation", supplemental=False)
    _validate_nested_identity_sources(original, expected_identity, "raw observation")
    if evidence_version == 2:
        validate_supplemental_record(
            original, supplemental_observation, expected_identity,
            expected_case_id=expected_case_id, expected_repeat_index=expected_repeat_index,
            expected_decision=expected_decision, expected_prompt_hashes=expected_prompt_hashes,
        )
    else:
        for field, expected in (expected_decision or {}).items():
            if original.get(field) != expected:
                raise ValueError(f"raw observation {field} mismatch")
        if expected_prompt_hashes is not None and original["prompt_hash"] not in expected_prompt_hashes:
            raise ValueError("raw observation prompt_hash mismatch")
    identity = record.get("derived_verified_identity")
    if not isinstance(identity, dict):
        raise ValueError("derived_verified_identity is required")
    validation = _validate_identity(identity, expected_identity)
    if validation["status"] != "matched":
        raise ValueError(
            f"derived identity mismatch: missing_fields={validation['missing_fields']}, "
            f"conflicts={validation['conflicts']}"
        )
    evidence_validation = _validate_identity(evidence["identity"], identity)
    if evidence_validation["status"] != "matched":
        raise ValueError(
            f"supplemental identity mismatch: missing_fields={evidence_validation['missing_fields']}, "
            f"conflicts={evidence_validation['conflicts']}"
        )
    recorded = record.get("derived_identity_validation")
    if (not isinstance(recorded, dict) or recorded.get("status") != "matched"
            or recorded.get("missing_fields") or recorded.get("conflicts")):
        raise ValueError("derived_identity_validation must be matched")
    return validation
