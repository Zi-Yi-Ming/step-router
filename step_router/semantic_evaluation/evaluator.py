"""Dataset loading, evaluation orchestration, and deterministic artifacts."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .metrics import build_comparisons, compute_metrics
from .provenance import DERIVED_RECORD_KIND, identity_values_equal, validate_derived_record
from .routing import (
    DIFFICULTIES,
    HYBRID_MODES,
    MODELS,
    STRATEGIES,
    EvaluationError,
    is_number,
    route_case,
    validate_threshold,
)

SPLITS = ("all", "development", "test")
ARTIFACTS = (
    "run.json", "predictions.jsonl", "metrics.json", "comparison.csv",
    "confusion_matrix.csv", "latency.csv", "analysis.md",
)
CASE_FIELDS = (
    "id", "family_id", "language", "category", "messages", "tools", "difficulty",
    "preferred_model", "acceptable_models", "requires_history", "active_tool_loop",
    "label_confidence", "rationale", "source", "split", "tags", "explicit_model",
)
NATIVE_RULE_SOURCE = "native-router-v0.5.0"
NATIVE_RULE_EXECUTION_KIND = "native_rule_with_mock_upstream"
EXPLICIT_MODEL_ALIASES = {
    "step-5": "step-5-explicit",
    "step-3.7-flash": "step-3.7-flash-explicit",
}


def _require(mapping: Any, key: str, context: str) -> Any:
    if not isinstance(mapping, dict) or key not in mapping:
        raise EvaluationError(f"{context}: missing required field {key!r}")
    return mapping[key]


def _nonempty_string(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EvaluationError(f"{context}: expected a non-empty string")
    return value


def validate_dataset(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise EvaluationError("dataset must be a JSON object")
    schema_version = _require(value, "schema_version", "dataset")
    if isinstance(schema_version, bool) or not (
        isinstance(schema_version, str) and schema_version.strip()
        or isinstance(schema_version, int) and schema_version > 0
    ):
        raise EvaluationError("dataset.schema_version must be a non-empty string or positive integer")
    for key in ("dataset_version", "source"):
        _nonempty_string(_require(value, key, "dataset"), f"dataset.{key}")
    seed = _require(value, "seed", "dataset")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise EvaluationError("dataset.seed must be an integer")
    cases = _require(value, "cases", "dataset")
    if not isinstance(cases, list):
        raise EvaluationError("dataset.cases must be a list")

    ids: set[str] = set()
    family_splits: dict[str, str] = {}
    for index, case in enumerate(cases):
        context = f"dataset.cases[{index}]"
        if not isinstance(case, dict):
            raise EvaluationError(f"{context}: expected an object")
        for key in CASE_FIELDS:
            _require(case, key, context)
        case_id = _nonempty_string(case["id"], f"{context}.id")
        if case_id in ids:
            raise EvaluationError(f"duplicate case id: {case_id}")
        ids.add(case_id)
        family_id = _nonempty_string(case["family_id"], f"{context}.family_id")
        split = case["split"]
        if split not in ("development", "test"):
            raise EvaluationError(f"{context}.split must be development or test")
        previous = family_splits.setdefault(family_id, split)
        if previous != split:
            raise EvaluationError(f"family {family_id!r} appears in both development and test splits")
        if case["language"] not in ("zh", "en", "mixed"):
            raise EvaluationError(f"{context}.language must be zh, en, or mixed")
        _nonempty_string(case["category"], f"{context}.category")
        if not isinstance(case["messages"], list):
            raise EvaluationError(f"{context}.messages must be a list")
        if not isinstance(case["tools"], list):
            raise EvaluationError(f"{context}.tools must be a list")
        if case["difficulty"] not in DIFFICULTIES:
            raise EvaluationError(f"{context}.difficulty is invalid")
        if case["preferred_model"] not in MODELS:
            raise EvaluationError(f"{context}.preferred_model is invalid")
        acceptable = case["acceptable_models"]
        if (not isinstance(acceptable, list) or not acceptable
                or any(model not in MODELS for model in acceptable)
                or len(set(acceptable)) != len(acceptable)):
            raise EvaluationError(f"{context}.acceptable_models must contain unique valid models")
        if case["preferred_model"] not in acceptable:
            raise EvaluationError(f"{context}.preferred_model must be acceptable")
        for key in ("requires_history", "active_tool_loop"):
            if not isinstance(case[key], bool):
                raise EvaluationError(f"{context}.{key} must be boolean")
        confidence = case["label_confidence"]
        numeric_confidence = is_number(confidence) and 0 <= float(confidence) <= 1
        categorical_confidence = (
            isinstance(confidence, str) and confidence.strip().lower() in {"low", "medium", "high"}
        )
        if not numeric_confidence and not categorical_confidence:
            raise EvaluationError(
                f"{context}.label_confidence must be in [0, 1] or low/medium/high"
            )
        _nonempty_string(case["rationale"], f"{context}.rationale")
        _nonempty_string(case["source"], f"{context}.source")
        if not isinstance(case["tags"], list) or any(not isinstance(tag, str) for tag in case["tags"]):
            raise EvaluationError(f"{context}.tags must be a list of strings")
        if case["explicit_model"] is not None and case["explicit_model"] not in MODELS:
            raise EvaluationError(f"{context}.explicit_model is invalid")
    return value


def load_dataset(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise EvaluationError(f"cannot read dataset {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise EvaluationError(f"invalid dataset JSON {path}: {exc}") from exc
    return validate_dataset(value)


def select_cases(dataset: dict[str, Any], split: str) -> list[dict[str, Any]]:
    if split not in SPLITS:
        raise EvaluationError(f"invalid split: {split}")
    validate_dataset(dataset)
    if split == "all":
        return list(dataset["cases"])
    return [case for case in dataset["cases"] if case["split"] == split]


def file_hash(path: str | Path | None) -> str | None:
    if path is None:
        return None
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: str | Path, kind: str) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    path = Path(path)
    records: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise EvaluationError(f"cannot read {kind} JSONL {path}: {exc}") from exc
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            failures.append({"input": kind, "line": line_number, "reason": f"invalid_json: {exc.msg}"})
            continue
        if (not isinstance(record, dict) or not isinstance(record.get("id"), str)
                or not record["id"].strip()):
            failures.append({"input": kind, "line": line_number, "reason": "missing_or_invalid_id"})
            continue
        if record["id"] in records:
            failures.append({"input": kind, "line": line_number, "id": record["id"], "reason": "duplicate_id"})
            continue
        records[record["id"]] = record
    return records, failures


def _index_observations(
    observations: list[dict[str, Any]] | dict[str, dict[str, Any]] | None,
    kind: str,
    case_ids: set[str],
    failures: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    if observations is None:
        return {}
    if isinstance(observations, dict):
        records = dict(observations)
    else:
        records = {}
        for index, record in enumerate(observations):
            if (not isinstance(record, dict) or not isinstance(record.get("id"), str)
                    or not record["id"].strip()):
                failures.append({"input": kind, "index": index, "reason": "missing_or_invalid_id"})
                continue
            if record["id"] in records:
                failures.append({"input": kind, "index": index, "id": record["id"], "reason": "duplicate_id"})
                continue
            records[record["id"]] = record
    for case_id in sorted(set(records) - case_ids):
        failures.append({"input": kind, "id": case_id, "reason": "unknown_case_id"})
    return records


def evaluate(
    dataset: dict[str, Any],
    *,
    decisions: list[dict[str, Any]] | dict[str, dict[str, Any]] | None = None,
    r2_results: list[dict[str, Any]] | dict[str, dict[str, Any]] | None = None,
    strategies: list[str] | tuple[str, ...] = STRATEGIES,
    hybrid_mode: str = "protect_only",
    confidence_threshold: float = 0.8,
    seed: int = 0,
    include_comparisons: bool = True,
) -> dict[str, Any]:
    validate_dataset(dataset)
    if hybrid_mode not in HYBRID_MODES:
        raise EvaluationError(f"unknown hybrid mode: {hybrid_mode}")
    threshold = validate_threshold(confidence_threshold)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise EvaluationError("seed must be an integer")
    requested = list(strategies)
    if any(strategy not in STRATEGIES for strategy in requested):
        raise EvaluationError("strategies contains an unknown strategy")
    selected_strategies = [strategy for strategy in STRATEGIES if strategy in requested]

    cases = list(dataset["cases"])
    case_ids = {case["id"] for case in cases}
    input_failures: list[dict[str, Any]] = []
    decision_records = _index_observations(decisions, "decisions", case_ids, input_failures)
    native_records = _index_observations(r2_results, "r2_results", case_ids, input_failures)
    predictions = [
        route_case(
            case,
            strategy,
            decision=decision_records.get(case["id"]),
            native=native_records.get(case["id"]),
            hybrid_mode=hybrid_mode,
            confidence_threshold=threshold,
        )
        for strategy in selected_strategies
        for case in cases
    ]
    metrics = compute_metrics(cases, predictions, selected_strategies)
    comparisons = build_comparisons(cases, predictions, selected_strategies) if include_comparisons else []
    return {
        "predictions": predictions,
        "metrics": metrics,
        "comparisons": comparisons,
        "input_failures": input_failures,
        "missing_records": {
            "decisions": sorted(case_ids - set(decision_records)),
            "r2_results": sorted(case_ids - set(native_records)),
        },
    }


def _git_sha() -> str | None:
    root = Path(__file__).resolve().parents[2]
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
            check=False, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() if completed.returncode == 0 and completed.stdout.strip() else None


def _runtime_versions() -> dict[str, Any]:
    try:
        yaml_version = importlib.metadata.version("PyYAML")
    except importlib.metadata.PackageNotFoundError:
        yaml_version = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pyyaml": yaml_version,
        "evaluator": "phase-4c-1",
    }


def _strategy_config(strategies: list[str], hybrid_mode: str, threshold: float) -> dict[str, Any]:
    configs = {
        "R0": {"kind": "fixed_policy", "selected_model": "step-5"},
        "R1": {"kind": "fixed_policy", "selected_model": "step-3.7-flash"},
        "R2": {"kind": "native_observation_only", "approximation": False},
        "R3": {
            "kind": "semantic_difficulty_mapping",
            "mapping": {"easy": "step-3.7-flash", "medium": "step-5", "hard": "step-5"},
            "difficulty_role": "classifier",
        },
        "R4": {
            "kind": "hybrid",
            "mode": hybrid_mode,
            "confidence_threshold": threshold,
            "protected_fields": ["explicit_model", "requires_history", "active_tool_loop"],
            "difficulty_role": "diagnostic",
        },
    }
    return {strategy: configs[strategy] for strategy in strategies}


def _policy_mapping(value: Any, key: str, context: str) -> dict[str, Any]:
    section = _require(value, key, context)
    if not isinstance(section, dict):
        raise EvaluationError(f"{context}.{key} must be an object")
    return section


def _policy_string(value: dict[str, Any], key: str, context: str) -> str:
    return _nonempty_string(_require(value, key, context), f"{context}.{key}")


def _validate_sha256(value: Any, context: str) -> str:
    if (not isinstance(value, str) or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)):
        raise EvaluationError(f"{context}: expected a lowercase SHA-256 hex digest")
    return value


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _native_request_body(case: dict[str, Any]) -> dict[str, Any]:
    explicit = case["explicit_model"]
    body = {
        "model": EXPLICIT_MODEL_ALIASES.get(explicit, "step-router"),
        "messages": case.get("messages") or [],
        "max_tokens": 64,
        "temperature": 0,
        "stream": False,
    }
    if case.get("tools"):
        body["tools"] = case["tools"]
    return body


def _validate_native_observation_identity(
    case: dict[str, Any], record: dict[str, Any]
) -> None:
    case_id = case["id"]
    repeat_index = record.get("repeat_index")
    if repeat_index is None:
        raise EvaluationError(
            f"frozen policy r2_results {case_id}: missing repeat_index; identity is unverifiable"
        )
    if type(repeat_index) is not int or repeat_index != 0:
        raise EvaluationError(
            f"frozen policy r2_results {case_id}: repeat_index must be 0"
        )
    body = _native_request_body(case)
    expected = {
        "execution_kind": NATIVE_RULE_EXECUTION_KIND,
        "requested_model": body["model"],
        "source": NATIVE_RULE_SOURCE,
        "request_hash": _canonical_hash(body),
    }
    for field, expected_value in expected.items():
        actual = record.get(field)
        if actual is None:
            raise EvaluationError(
                f"frozen policy r2_results {case_id}: missing {field}; identity is unverifiable"
            )
        if actual != expected_value:
            raise EvaluationError(f"frozen policy r2_results {case_id}: {field} mismatch")


def _reject_frozen_input_failures(failures: list[dict[str, Any]]) -> None:
    if not failures:
        return
    failure = failures[0]
    location = failure.get("line", failure.get("index", "?"))
    case_id = f" {failure['id']!r}" if "id" in failure else ""
    raise EvaluationError(
        f"frozen policy {failure['input']} input{case_id} at {location}: {failure['reason']}"
    )


def _validate_decision_identity_consistency(
    case_id: str, record: dict[str, Any], expected_identity: dict[str, Any]
) -> None:
    for source_name in ("expected_model_identity", "observed_model_identity", "runtime_meta"):
        source = record.get(source_name)
        if source is None:
            continue
        if not isinstance(source, dict):
            raise EvaluationError(
                f"frozen policy decision {case_id}: {source_name} must be an object"
            )
        for field, expected in expected_identity.items():
            actual = source.get(field)
            if actual in (None, ""):
                continue
            if not identity_values_equal(field, actual, expected):
                raise EvaluationError(
                    f"frozen policy decision {case_id}: {source_name}.{field} mismatch"
                )

    sources = record.get("model_id_sources")
    if sources is not None:
        if not isinstance(sources, dict):
            raise EvaluationError(
                f"frozen policy decision {case_id}: model_id_sources must be an object"
            )
        payload_model = sources.get("payload")
        meta_model = sources.get("meta")
        if payload_model not in (None, "") and meta_model not in (None, ""):
            if not (
                identity_values_equal("model_id", payload_model, meta_model)
                or identity_values_equal("model_id", meta_model, payload_model)
            ):
                raise EvaluationError(
                    f"frozen policy decision {case_id}: model_id_sources conflict"
                )
        for source_name, actual in sources.items():
            if actual in (None, ""):
                continue
            expected = expected_identity.get("model_id")
            if expected is not None and not identity_values_equal("model_id", actual, expected):
                raise EvaluationError(
                    f"frozen policy decision {case_id}: model_id_sources.{source_name} mismatch"
                )

    validation = record.get("identity_validation")
    if validation is not None:
        if not isinstance(validation, dict):
            raise EvaluationError(
                f"frozen policy decision {case_id}: identity_validation must be an object"
            )
        if validation.get("status") == "conflict" or validation.get("conflicts"):
            raise EvaluationError(
                f"frozen policy decision {case_id}: identity_validation conflict"
            )


def _decision_state(case: dict[str, Any], input_view: str) -> Any:
    if input_view == "request-json":
        return {"messages": case.get("messages") or [], "tools": case.get("tools") or []}
    if input_view != "current-user":
        raise EvaluationError(f"frozen policy input_view is unsupported: {input_view!r}")
    for message in reversed(case.get("messages") or []):
        content = message.get("content")
        if message.get("role") == "user" and isinstance(content, str) and content:
            return content
    raise EvaluationError(f"frozen policy case {case.get('id', '<unknown>')} has no non-empty user message")


def _validate_strategy_policy(
    policy: dict[str, Any],
    selected_strategies: list[str],
    hybrid_mode: str,
    threshold: float,
) -> None:
    strategies = _policy_mapping(policy, "strategies", "frozen policy")
    definitions = {
        strategy: _policy_mapping(strategies, strategy, "frozen policy.strategies")
        for strategy in selected_strategies
    }
    if "R0" in definitions and definitions["R0"].get("model") != "step-5":
        raise EvaluationError("frozen policy R0 model mismatch")
    if "R1" in definitions and definitions["R1"].get("model") != "step-3.7-flash":
        raise EvaluationError("frozen policy R1 model mismatch")
    if "R2" in definitions and definitions["R2"].get("approximation") is not False:
        raise EvaluationError("frozen policy R2 approximation must be false")

    if "R3" in definitions or "R4" in definitions:
        r3 = _policy_mapping(strategies, "R3", "frozen policy.strategies")
        mapping = _policy_mapping(r3, "mapping", "frozen policy.strategies.R3")
        expected_mapping = {"easy": "step-3.7-flash", "medium": "step-5", "hard": "step-5"}
        if mapping != expected_mapping:
            raise EvaluationError("frozen policy R3 mapping mismatch")

    if "R4" in definitions:
        r4 = definitions["R4"]
        mode = _policy_string(r4, "mode", "frozen policy.strategies.R4")
        if mode != hybrid_mode:
            raise EvaluationError("frozen policy R4 mode mismatch")
        protected_fields = _require(r4, "protected_fields", "frozen policy.strategies.R4")
        if protected_fields != ["explicit_model", "requires_history", "active_tool_loop"]:
            raise EvaluationError("frozen policy R4 protected_fields mismatch")
        threshold_used = r4.get("threshold_used")
        if mode == "rule_simple_review":
            try:
                policy_threshold = validate_threshold(
                    _require(r4, "confidence_threshold", "frozen policy.strategies.R4")
                )
            except EvaluationError as exc:
                raise EvaluationError(f"frozen policy R4 threshold invalid: {exc}") from exc
            if threshold_used is not True:
                raise EvaluationError("frozen policy R4 threshold_used must be true for rule_simple_review")
            if policy_threshold != threshold:
                raise EvaluationError("frozen policy R4 threshold mismatch")
        elif threshold_used is not False:
            raise EvaluationError("frozen policy R4 threshold_used must be false for the selected mode")


def _validate_frozen_policy(
    policy: dict[str, Any],
    *,
    dataset: dict[str, Any],
    dataset_sha256: str,
    cases: list[dict[str, Any]],
    decisions_path: str | Path | None,
    decisions: dict[str, dict[str, Any]],
    r2_results_path: str | Path | None,
    native_results: dict[str, dict[str, Any]],
    selected_strategies: list[str],
    hybrid_mode: str,
    threshold: float,
) -> None:
    case_by_id = {case["id"]: case for case in cases}
    case_ids = set(case_by_id)
    _policy_string(policy, "policy_revision", "frozen policy")
    _policy_string(policy, "selection_split", "frozen policy")
    dataset_policy = _policy_mapping(policy, "dataset", "frozen policy")
    version = _policy_string(dataset_policy, "version", "frozen policy.dataset")
    expected_hash = _validate_sha256(
        _require(dataset_policy, "sha256", "frozen policy.dataset"), "frozen policy.dataset.sha256"
    )
    if version != dataset["dataset_version"]:
        raise EvaluationError("frozen policy dataset version mismatch")
    if expected_hash != dataset_sha256:
        raise EvaluationError("frozen policy dataset sha256 mismatch")

    _validate_strategy_policy(policy, selected_strategies, hybrid_mode, threshold)

    if "R3" in selected_strategies or "R4" in selected_strategies:
        if decisions_path is None:
            raise EvaluationError("frozen policy decisions input is required for R3/R4")
        missing_decisions = sorted(case_ids - set(decisions))
        if missing_decisions:
            raise EvaluationError(
                f"frozen policy decisions identity is unverifiable: missing records {missing_decisions}"
            )
        selected_decisions = [decisions[case_id] for case_id in sorted(case_ids)]
        if not selected_decisions:
            raise EvaluationError("frozen policy decisions identity is unverifiable: no selected records")
        model = _policy_mapping(policy, "model", "frozen policy")
        expected_identity = {
            "model_id": _policy_string(model, "id", "frozen policy.model"),
            "revision": _policy_string(model, "revision", "frozen policy.model"),
            "model_sha256": _validate_sha256(
                _require(model, "model_sha256", "frozen policy.model"), "frozen policy.model.model_sha256"
            ),
        }
        expected_nested_identity: dict[str, Any] = dict(expected_identity)
        if "manifest_sha256" in model:
            expected_nested_identity["manifest_sha256"] = _validate_sha256(
                model["manifest_sha256"], "frozen policy.model.manifest_sha256"
            )
        else:
            expected_nested_identity["manifest_sha256"] = None
        decision_policy = _policy_mapping(policy, "decision", "frozen policy")
        input_view = _policy_string(decision_policy, "input_view", "frozen policy.decision")
        if input_view not in {"current-user", "request-json"}:
            raise EvaluationError("frozen policy decision input_view is unsupported")
        instructions = _policy_string(decision_policy, "instructions", "frozen policy.decision")
        criteria = _policy_mapping(decision_policy, "criteria", "frozen policy.decision")
        if set(criteria) != set(DIFFICULTIES) or any(
            not isinstance(value, str) or not value.strip() for value in criteria.values()
        ):
            raise EvaluationError("frozen policy decision criteria mismatch")
        question = {"type": "choice", "instructions": instructions, "criteria": criteria}
        prompt_sha256 = _validate_sha256(
            _require(decision_policy, "prompt_sha256", "frozen policy.decision"),
            "frozen policy.decision.prompt_sha256",
        )
        if prompt_sha256 != _canonical_hash({"question": question}):
            raise EvaluationError("frozen policy decision prompt_sha256 mismatch")
        expected_decision = {
            "question_profile": _policy_string(
                decision_policy, "question_profile", "frozen policy.decision"
            ),
            "input_view": input_view,
        }
        for key in ("class_order", "confidence_definition"):
            if key in decision_policy:
                expected_decision[key] = decision_policy[key]
        for record in selected_decisions:
            case_id = record.get("id", "<unknown>")
            case = case_by_id[case_id]
            state = _decision_state(case, input_view)
            expected_prompt_hashes = {
                _canonical_hash({
                    "state": state,
                    "questions": {"complexity": question},
                    "options": {"return_meta": True},
                }),
                _canonical_hash({"state": state, "questions": {"complexity": question}}),
            }
            identity_record = record
            if record.get("record_kind") == DERIVED_RECORD_KIND:
                try:
                    validate_derived_record(
                        record, expected_nested_identity, expected_case_id=case_id, expected_repeat_index=0,
                        expected_decision=expected_decision, expected_prompt_hashes=expected_prompt_hashes,
                    )
                except ValueError as exc:
                    raise EvaluationError(str(exc)) from exc
                identity_record = record["derived_verified_identity"]
            repeat_index = record.get("repeat_index")
            if repeat_index is None:
                raise EvaluationError(
                    f"frozen policy decision {case_id}: missing repeat_index; identity is unverifiable"
                )
            if type(repeat_index) is not int or repeat_index != 0:
                raise EvaluationError(
                    f"frozen policy decision {case_id}: repeat_index must be 0"
                )
            for key, expected in {**expected_identity, **expected_decision}.items():
                actual = identity_record.get(key) if key in expected_identity else record.get(key)
                if actual is None:
                    raise EvaluationError(
                        f"frozen policy decision {case_id}: missing {key}; identity is unverifiable"
                    )
                if not identity_values_equal(key, actual, expected):
                    raise EvaluationError(f"frozen policy decision {case_id}: {key} mismatch")
            if "manifest_sha256" in expected_nested_identity:
                actual_manifest_sha256 = identity_record.get("manifest_sha256")
                if actual_manifest_sha256 not in (None, "") and actual_manifest_sha256 != expected_nested_identity["manifest_sha256"]:
                    raise EvaluationError(
                        f"frozen policy decision {case_id}: manifest_sha256 mismatch"
                    )
            _validate_decision_identity_consistency(
                case_id, record, expected_nested_identity
            )
            actual_prompt_hash = record.get("prompt_hash")
            if actual_prompt_hash is None:
                raise EvaluationError(
                    f"frozen policy decision {case_id}: missing prompt_hash; identity is unverifiable"
                )
            if actual_prompt_hash not in expected_prompt_hashes:
                raise EvaluationError(f"frozen policy decision {case_id}: prompt_hash mismatch")

    needs_native = "R2" in selected_strategies or (
        "R4" in selected_strategies and hybrid_mode == "rule_simple_review"
    )
    if needs_native:
        if r2_results_path is None:
            raise EvaluationError("frozen policy r2_results input is required for the selected strategies")
        missing_native = sorted(case_ids - set(native_results))
        if missing_native:
            raise EvaluationError(
                f"frozen policy r2_results are unverifiable: missing records {missing_native}"
            )
        for case_id in sorted(case_ids):
            _validate_native_observation_identity(case_by_id[case_id], native_results[case_id])


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})


def _analysis(dataset: dict[str, Any], metrics: dict[str, Any], comparisons: list[dict[str, Any]]) -> str:
    lines = [
        "# Semantic routing evaluation",
        "",
        "This report is an **offline composition** of supplied observations and routing rules. "
        "It does not claim native-router integration or live model execution.",
        "",
        f"Dataset: `{dataset['dataset_version']}`; selected cases: {dataset['case_count']}.",
        "",
        "## Strategy summary",
        "",
        "| Strategy | ok | unavailable | timeout | error | not_executed | Preferred agreement | Acceptable |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for strategy, summary in metrics["strategies"].items():
        statuses = summary["status_counts"]
        preferred = summary["model_routing"]["preferred_agreement"]["rate"]
        acceptable = summary["model_routing"]["acceptable"]["rate"]
        lines.append(
            f"| {strategy} | {statuses['ok']} | {statuses['unavailable']} | {statuses['timeout']} | "
            f"{statuses['error']} | {statuses['not_executed']} | {preferred} | {acceptable} |"
        )

    def display(metric: dict[str, Any]) -> str:
        if metric["rate"] is None:
            return "null"
        return f"{metric['numerator']}/{metric['denominator']} ({metric['rate']})"

    lines.extend([
        "",
        "## Canonical routing metrics",
        "",
        "Rates use successfully routed cases as denominators; eligible and unrouted counts are in `metrics.json`.",
        "",
        "| Strategy | step5_preferred_to_flash_rate | unsafe_downgrade_rate | over_routing_rate | "
        "easy_over_routing_rate | both_acceptable_selection (Flash) | both_acceptable_selection (Step 5) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for strategy, summary in metrics["strategies"].items():
        routing = summary["model_routing"]
        both = routing["both_acceptable_selection"]
        lines.append(
            f"| {strategy} | {display(routing['step5_preferred_to_flash_rate'])} | "
            f"{display(routing['unsafe_downgrade_rate'])} | {display(routing['over_routing_rate'])} | "
            f"{display(routing['easy_over_routing_rate'])} | {display(both['flash'])} | {display(both['step5'])} |"
        )
    lines.extend([
        "",
        "R2 uses only supplied native-router JSONL observations; missing observations remain unavailable. "
        "R3 difficulty metrics are classifier metrics. R4 difficulty metrics are diagnostic only because "
        "protection and hybrid rules can override the semantic prediction.",
        "",
        "Latency summaries are descriptive. Repeated observations are not independent task samples. "
        "Paired confidence intervals, when present, use a normal approximation on shared case IDs.",
        "",
        "## Paired comparisons",
        "",
    ])
    if not comparisons:
        lines.append("No strategy pairs were compared.")
    for comparison in comparisons:
        lines.append(f"### {comparison['left_strategy']} vs {comparison['right_strategy']}")
        lines.append("")
        lines.append("| Metric | Paired n | Left minus right | Approximate 95% CI |")
        lines.append("|---|---:|---:|---:|")
        for metric in comparison["metrics"]:
            low = metric["ci95_low"]
            high = metric["ci95_high"]
            interval = f"[{low}, {high}]" if low is not None and high is not None else "null"
            lines.append(f"| {metric['metric']} | {metric['paired_n']} | {metric['difference']} | {interval} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _write_artifacts(
    output_dir: Path,
    run: dict[str, Any],
    result: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "run.json", run)
    with (output_dir / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in result["predictions"]:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n")
    _write_json(output_dir / "metrics.json", result["metrics"])

    comparison_rows = [
        {"left_strategy": comparison["left_strategy"],
         "right_strategy": comparison["right_strategy"], **metric}
        for comparison in result["comparisons"]
        for metric in comparison["metrics"]
    ]
    _write_csv(output_dir / "comparison.csv", [
        "left_strategy", "right_strategy", "metric", "paired_n", "left_numerator",
        "left_denominator", "right_numerator", "right_denominator", "difference",
        "ci95_low", "ci95_high", "ci_method",
    ], comparison_rows)

    confusion_rows = []
    latency_rows = []
    for strategy, summary in result["metrics"]["strategies"].items():
        difficulty = summary["difficulty"]
        if difficulty is not None:
            for actual, predicted_row in difficulty["confusion_matrix"].items():
                for predicted, count in predicted_row.items():
                    confusion_rows.append({
                        "strategy": strategy, "role": difficulty["role"], "actual": actual,
                        "predicted": predicted, "count": count,
                    })
        latency_rows.append({"strategy": strategy, **summary["latency"]})
    _write_csv(output_dir / "confusion_matrix.csv",
               ["strategy", "role", "actual", "predicted", "count"], confusion_rows)
    _write_csv(output_dir / "latency.csv", [
        "strategy", "unit", "sample_count", "task_sample_count", "family_sample_count",
        "mean", "p50", "p95", "p99", "percentile_method", "repeats_not_independent",
    ], latency_rows)
    (output_dir / "analysis.md").write_text(
        _analysis(run["dataset"], result["metrics"], result["comparisons"]), encoding="utf-8"
    )


def run_evaluation(
    dataset_path: str | Path,
    output_dir: str | Path,
    *,
    split: str = "all",
    strategies: list[str] | tuple[str, ...] = STRATEGIES,
    decisions_path: str | Path | None = None,
    r2_results_path: str | Path | None = None,
    hybrid_mode: str = "protect_only",
    confidence_threshold: float = 0.8,
    seed: int = 0,
    dry_run: bool = False,
    run_id: str = "semantic-evaluation",
    policy_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run an offline evaluation and write a self-contained artifact directory."""
    if split not in SPLITS:
        raise EvaluationError(f"invalid split: {split}")
    threshold = validate_threshold(confidence_threshold)
    _nonempty_string(run_id, "run_id")
    output_dir = Path(output_dir)
    if output_dir.exists():
        if not output_dir.is_dir():
            raise EvaluationError("output_dir must be a directory")
        if any(output_dir.iterdir()):
            raise EvaluationError("output_dir must be empty to avoid mixing independent runs")

    source_dataset = load_dataset(dataset_path)
    cases = select_cases(source_dataset, split)
    selected_dataset = dict(source_dataset)
    selected_dataset["cases"] = cases
    dataset_sha256 = file_hash(dataset_path)
    if dataset_sha256 is None:
        raise EvaluationError("dataset sha256 is unavailable")

    requested = list(strategies)
    if any(strategy not in STRATEGIES for strategy in requested):
        raise EvaluationError("strategies contains an unknown strategy")
    selected_strategies = [strategy for strategy in STRATEGIES if strategy in requested]
    needs_decisions = any(strategy in {"R3", "R4"} for strategy in selected_strategies)
    needs_native = "R2" in selected_strategies or (
        "R4" in selected_strategies and hybrid_mode == "rule_simple_review"
    )

    policy = None
    if policy_path is not None:
        try:
            policy = json.loads(Path(policy_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise EvaluationError(f"cannot read policy {policy_path}: {exc}") from exc
        if not isinstance(policy, dict):
            raise EvaluationError("policy must be a JSON object")

    decisions: dict[str, dict[str, Any]] = {}
    native_results: dict[str, dict[str, Any]] = {}
    input_failures: list[dict[str, Any]] = []
    decisions_loaded = decisions_path is not None and (policy is None or needs_decisions)
    native_loaded = r2_results_path is not None and (policy is None or needs_native)
    if decisions_loaded:
        decisions, failures = load_jsonl(decisions_path, "decisions")
        input_failures.extend(failures)
        if policy is not None:
            _reject_frozen_input_failures(failures)
    if native_loaded:
        native_results, failures = load_jsonl(r2_results_path, "r2_results")
        input_failures.extend(failures)
        if policy is not None:
            _reject_frozen_input_failures(failures)

    if policy is not None:
        _validate_frozen_policy(
            policy,
            dataset=source_dataset,
            dataset_sha256=dataset_sha256,
            cases=cases,
            decisions_path=decisions_path,
            decisions=decisions,
            r2_results_path=r2_results_path,
            native_results=native_results,
            selected_strategies=selected_strategies,
            hybrid_mode=hybrid_mode,
            threshold=threshold,
        )

    result = evaluate(
        selected_dataset,
        decisions=decisions,
        r2_results=native_results,
        strategies=strategies,
        hybrid_mode=hybrid_mode,
        confidence_threshold=threshold,
        seed=seed,
    )
    result["input_failures"] = input_failures + result["input_failures"]
    if policy is not None:
        _reject_frozen_input_failures(result["input_failures"])

    dataset_info = {
        "path": str(dataset_path),
        "sha256": dataset_sha256,
        "schema_version": source_dataset["schema_version"],
        "dataset_version": source_dataset["dataset_version"],
        "source": source_dataset["source"],
        "dataset_seed": source_dataset["seed"],
        "case_count": len(cases),
        "selected_split": split,
        "available_splits": {
            name: sum(case["split"] == name for case in source_dataset["cases"])
            for name in ("development", "test")
        },
    }
    args = {
        "dataset": str(dataset_path),
        "output_dir": str(output_dir),
        "split": split,
        "strategies": selected_strategies,
        "decisions": str(decisions_path) if decisions_path is not None else None,
        "r2_results": str(r2_results_path) if r2_results_path is not None else None,
        "hybrid_mode": hybrid_mode,
        "confidence_threshold": threshold,
        "seed": seed,
        "dry_run": dry_run,
        "run_id": run_id,
        "policy": str(policy_path) if policy_path is not None else None,
    }
    evaluation_mode = "frozen_policy" if policy is not None else "exploratory"
    policy_info = {
        "path": str(policy_path) if policy_path is not None else None,
        "sha256": file_hash(policy_path),
        "policy_revision": policy.get("policy_revision") if policy else None,
        "validation": "verified" if policy is not None else "not_requested",
    }
    tuning = {
        "selection_split": policy.get("selection_split") if policy else None,
        "frozen_from_recorded_args": policy is not None,
        "test_set_tuning_performed": None,
        "note": (
            "Frozen policy validated against dataset, strategy arguments, and supplied observation identity. "
            "The evaluator does not assert whether test-set tuning occurred."
            if policy is not None else
            "Exploratory evaluation; no frozen-policy validation was requested."
        ),
    }
    skips: list[dict[str, Any]] = []
    if decisions_loaded and result["missing_records"]["decisions"]:
        skips.append({
            "type": "skip", "input": "decisions",
            "case_ids": result["missing_records"]["decisions"], "reason": "missing_records",
        })
    if native_loaded and result["missing_records"]["r2_results"]:
        skips.append({
            "type": "skip", "input": "r2_results",
            "case_ids": result["missing_records"]["r2_results"], "reason": "missing_records",
        })
    if decisions_path is None and needs_decisions:
        skips.append({"type": "skip", "strategies": ["R3", "R4"], "reason": "decisions_not_supplied"})
    if r2_results_path is None and needs_native:
        affected = ["R2"] if "R2" in selected_strategies else []
        if hybrid_mode == "rule_simple_review" and "R4" in selected_strategies:
            affected.append("R4")
        skips.append({"type": "skip", "strategies": affected, "reason": "r2_results_not_supplied"})

    if dry_run:
        return {
            "dry_run": True,
            "run_id": run_id,
            "evaluation_mode": evaluation_mode,
            "dataset": dataset_info,
            "args": args,
            "strategy_config": _strategy_config(selected_strategies, hybrid_mode, threshold),
            "input_hashes": {
                "dataset": dataset_info["sha256"],
                "decisions": file_hash(decisions_path),
                "r2_results": file_hash(r2_results_path),
                "policy": file_hash(policy_path),
            },
            "policy": policy_info,
            "tuning": tuning,
            "status_counts": {
                strategy: result["metrics"]["strategies"][strategy]["status_counts"]
                for strategy in selected_strategies
            },
            "failures": result["input_failures"],
            "skips": skips,
            "missing_records": result["missing_records"],
            "would_write": [str(output_dir / name) for name in ARTIFACTS],
        }

    run = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "run_id": run_id,
        "evaluation_mode": evaluation_mode,
        "git_sha": _git_sha(),
        "dataset": dataset_info,
        "args": args,
        "seed": seed,
        "strategy_config": _strategy_config(selected_strategies, hybrid_mode, threshold),
        "input_hashes": {
            "dataset": dataset_info["sha256"],
            "decisions": file_hash(decisions_path),
            "r2_results": file_hash(r2_results_path),
            "policy": file_hash(policy_path),
        },
        "policy": policy_info,
        "runtime": _runtime_versions(),
        "failures": result["input_failures"],
        "skips": skips,
        "missing_records": result["missing_records"],
        "tuning": tuning,
        "provenance": {
            "native_integration": False,
            "data_kind": "offline_composition_of_supplied_observations",
            "r2_approximation": False,
            "note": "No live router or model API is called by this evaluator.",
        },
    }
    _write_artifacts(output_dir, run, result)
    return run
