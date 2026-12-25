"""Offline recheck of sanitized three-model held-out predictions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any

from .routing import DIFFICULTIES, FLASH, MODELS, STEP
from .vela_comparison import build_comparison

DATASET_PATH = "tests/fixtures/semantic_routing/cases.json"
FIXTURE_PATH = "tests/fixtures/semantic_routing/heldout_three_model_decisions.json"
DEFAULT_RESAMPLES = 5000
DEFAULT_SEED = 20261225
DEFAULT_CASE_COUNT = 80
EXPECTED_DATASET_SHA256 = "e8fb09100fe02f4b40266e1a0b8e6c520b361be44e15702ee96ce304379a87d7"
EXPECTED_FIXTURE_SHA256 = "50844d9ce17e61aee6eb082aaf4da2a2286f0b1a4afb3eb4ec5c9661af7251f9"
EXPECTED_SOURCE_HASHES = {
    "r2": "34cbac7ed3f7086d097e21927a35d86cdee0e9329b3aadac5f6c00eb0abb2140",
    "kai_standalone": "c5d71859835167afb23e26b7dff4992a18a8e1d6ae2a3cad148243a9a03fcad6",
    "vela_standalone": "d79248aaaa51ff9647b6039df09bf4b8e59e5aa80f19dad1de8a476547e24c0c",
    "pico_standalone": "e7d7c4acafeb8b87d167e21a337e96fde116d6f5c0aa8fa483a7c34841d22a70",
    "kai_native": "234f6b19568311c287f3c071daf34ccefb867016d0bdb5640faea31f81b5faf4",
    "vela_native": "e17f7146637d0dcb66481d5ed3830a7fdf0e7a0d833bf766fc0805feee34f9e9",
    "pico_native": "bde810d077efc5659d5ea823a1c395e5043fc2f6b21d4722514b56584791afae",
}
EXPECTED_POLICIES = {
    "kai": {
        "path": "config/semantic-routing-policy.json",
        "revision": "phase-4c-1-v1.1",
        "sha256": "2f5f1518adfc2a9ab2025f896b74dc839525012dfb4f32a8ddb586b437f1162a",
    },
    "vela": {
        "path": "config/semantic-routing-vela-policy.json",
        "revision": "phase-4c-2-vela-v1",
        "sha256": "474768dcbc5ba020ea072f846f2ff42d16ad27c7c800b664322fde5383ffb04c",
    },
    "pico": {
        "path": "config/semantic-routing-pico-policy.json",
        "revision": "phase-4c-2-pico-v1",
        "sha256": "a016bd3eb5cf05c891ecc73a83f2ede4a3e0f7e141ca48641f855d79d4f26e55",
    },
}
MODEL_NAMES = ("kai", "vela", "pico")
MODEL_IDENTITIES = {
    "kai": {
        "id": "vllm-sr/Decision-2.0-Kai-0.6B",
        "revision": "cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764",
        "model_sha256": "bb806f31a14d4532a1b5e00984442128f47f46cbbc68e57e7623327c81cfb983",
        "manifest_sha256": "ca7bf2cff1494a5bfc51f4271f52557da0f3ce3b6f0f6e7a2b4118cb4965e92e",
    },
    "vela": {
        "id": "vllm-sr/Vela-2.0-0.3B",
        "revision": "a3209a50dc3ebd7e3b7520440d8fba666000f4c4",
        "model_sha256": "7e786f91413961d76a8b85318f70fea1509124fe33709a8c12d6badf8d2ccda4",
        "manifest_sha256": None,
    },
    "pico": {
        "id": "vllm-sr/vela3.1-pico-150m",
        "revision": "dad77ad7a83c884b3e608a58c13cf25beba00803",
        "model_sha256": "d3421c0e7d3510bb438179369402a6e1c6ada6bdab7aa217e630e4dee380c268",
        "manifest_sha256": None,
    },
}
SOURCE_NAMES = (
    "r2", "kai_standalone", "vela_standalone", "pico_standalone",
    "kai_native", "vela_native", "pico_native",
)
RECORD_FIELDS = {
    "case_id", "entry", "explicit_model", "r2_model", "r2_decision",
    "kai_predicted_difficulty", "kai_standalone_model", "kai_native_model", "kai_native_decision",
    "vela_predicted_difficulty", "vela_standalone_model", "vela_native_model", "vela_native_decision",
    "pico_predicted_difficulty", "pico_standalone_model", "pico_native_model", "pico_native_decision",
}
TOP_LEVEL_FIELDS = {
    "schema_version", "dataset_version", "dataset_sha256", "record_kind", "repeat_handling",
    "statement", "models", "policies", "sources", "records",
}


class RecheckError(ValueError):
    """Raised when the dataset or sanitized fixture fails validation."""


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _load_json(path: Path, label: str) -> tuple[Any, str]:
    try:
        value = path.read_bytes()
    except OSError as exc:
        raise RecheckError(f"cannot read {label}: {exc}") from exc
    try:
        parsed = json.loads(value.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RecheckError(f"invalid {label} JSON: {exc}") from exc
    return parsed, _sha256(value)


def _valid_hash(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _validate_policies(root: Path, fixture: dict[str, Any], expected: dict[str, dict[str, Any]]) -> None:
    policies = fixture.get("policies")
    if not isinstance(policies, dict) or set(policies) != set(MODEL_NAMES):
        raise RecheckError("fixture policies must contain kai, vela, pico")
    for model in MODEL_NAMES:
        expected_policy = expected[model]
        binding = policies[model]
        if not isinstance(binding, dict) or binding.get("path") != expected_policy["path"]:
            raise RecheckError(f"fixture {model} policy path mismatch")
        if binding.get("sha256") != expected_policy["sha256"] or binding.get("revision") != expected_policy["revision"]:
            raise RecheckError(f"fixture {model} policy hash/revision mismatch")
        if binding.get("model") != MODEL_IDENTITIES[model]:
            raise RecheckError(f"fixture {model} policy model mismatch")
        policy_path = root / expected_policy["path"]
        try:
            raw = policy_path.read_bytes()
        except OSError as exc:
            raise RecheckError(f"cannot read {model} policy: {exc}") from exc
        if _sha256(raw) != expected_policy["sha256"]:
            raise RecheckError(f"{model} policy file hash mismatch")


def _validate_sources(fixture: dict[str, Any], expected: dict[str, str]) -> None:
    sources = fixture.get("sources")
    if not isinstance(sources, dict) or set(sources) != set(SOURCE_NAMES):
        raise RecheckError("fixture source set mismatch")
    for name in SOURCE_NAMES:
        source = sources[name]
        if not isinstance(source, dict) or set(source) != {"path", "sha256"}:
            raise RecheckError(f"fixture source {name} must contain only path and sha256")
        path = source["path"]
        if not isinstance(path, str) or not path or "\\" in path:
            raise RecheckError(f"fixture source {name} path must be a relative POSIX path")
        posix = PurePosixPath(path)
        if posix.is_absolute() or ".." in posix.parts or ":" in path:
            raise RecheckError(f"fixture source {name} path must be repository-relative")
        if source["sha256"] != expected[name] or not _valid_hash(source["sha256"]):
            raise RecheckError(f"fixture source {name} hash mismatch")


def _validate_records(fixture: dict[str, Any], cases: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    if set(fixture) != TOP_LEVEL_FIELDS:
        raise RecheckError("fixture top-level fields do not match the three-model schema")
    if fixture.get("schema_version") != 1:
        raise RecheckError("unsupported fixture schema_version")
    if fixture.get("record_kind") != "predictions_not_ground_truth":
        raise RecheckError("fixture must identify records as predictions, not ground truth")
    if "not ground truth" not in str(fixture.get("statement")):
        raise RecheckError("fixture prediction/ground-truth statement is missing")
    if "not independent" not in str(fixture.get("repeat_handling")):
        raise RecheckError("fixture repeat-handling statement is missing")
    if fixture.get("models") != MODEL_IDENTITIES:
        raise RecheckError("fixture model identities mismatch")
    records = fixture.get("records")
    if not isinstance(records, list):
        raise RecheckError("fixture.records must be a list")
    case_by_id = {case["id"]: case for case in cases}
    indexed = {}
    for record in records:
        if not isinstance(record, dict) or set(record) != RECORD_FIELDS:
            raise RecheckError("fixture record contains missing or forbidden fields")
        case_id = record.get("case_id")
        if case_id not in case_by_id:
            raise RecheckError(f"fixture contains unknown case id {case_id!r}")
        if case_id in indexed:
            raise RecheckError(f"fixture contains duplicate case id {case_id}")
        case = case_by_id[case_id]
        explicit = case.get("explicit_model")
        expected_entry = "explicit" if explicit is not None else "automatic"
        if record.get("entry") != expected_entry or record.get("explicit_model") != explicit:
            raise RecheckError(f"fixture entry/explicit binding mismatch for {case_id}")
        if record.get("r2_model") not in MODELS:
            raise RecheckError(f"fixture r2_model is invalid for {case_id}")
        for model in MODEL_NAMES:
            difficulty = record[f"{model}_predicted_difficulty"]
            if difficulty not in DIFFICULTIES:
                raise RecheckError(f"fixture {model} difficulty is invalid for {case_id}")
            expected_standalone = FLASH if difficulty == "easy" else STEP
            if record[f"{model}_standalone_model"] != expected_standalone:
                raise RecheckError(f"fixture {model} standalone route is inconsistent for {case_id}")
            if record[f"{model}_native_model"] not in MODELS:
                raise RecheckError(f"fixture {model} native model is invalid for {case_id}")
            if not isinstance(record[f"{model}_native_decision"], str):
                raise RecheckError(f"fixture {model} native decision is invalid for {case_id}")
        if explicit is not None and (
            record["r2_model"] != explicit
            or any(record[f"{model}_native_model"] != explicit for model in MODEL_NAMES)
        ):
            raise RecheckError(f"fixture explicit-entry route is inconsistent for {case_id}")
        indexed[case_id] = record
    missing = sorted(set(case_by_id) - set(indexed))
    if missing:
        raise RecheckError(f"fixture is missing case ids: {', '.join(missing)}")
    return indexed


def _comparison_inputs(cases: list[dict[str, Any]], records: dict[str, dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    inputs = {name: [] for name in SOURCE_NAMES}
    for case in cases:
        case_id = case["id"]
        record = records[case_id]
        inputs["r2"].append({
            "id": case_id, "status": "ok", "selected_model": record["r2_model"],
            "selected_decision": record["r2_decision"], "source": "native-router-v0.5.0",
            "repeat_index": 0, "latency_ms": None,
        })
        for model in MODEL_NAMES:
            inputs[f"{model}_standalone"].append({
                "id": case_id, "status": "ok", "difficulty": record[f"{model}_predicted_difficulty"],
                "confidence": None, "repeat_index": 0, "latency_ms": None,
            })
            inputs[f"{model}_native"].append({
                "id": case_id, "status": "ok", "selected_model": record[f"{model}_native_model"],
                "selected_decision": record[f"{model}_native_decision"], "source": "native-router-v0.5.0",
                "repeat_index": 0, "latency_ms": None,
            })
    return inputs


def _quality_view(result: dict[str, Any]) -> dict[str, Any]:
    view = dict(result)
    for key in ("performance", "resource_metrics", "pareto_analysis", "native_e2e_pareto_analysis"):
        view.pop(key, None)
    view["performance_status"] = "unknown_not_in_fixture"
    return view


def build_report(
    dataset_path: str | Path,
    fixture_path: str | Path,
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    expected_fixture_sha256: str = EXPECTED_FIXTURE_SHA256,
    expected_source_hashes: dict[str, str] | None = None,
    expected_policies: dict[str, dict[str, Any]] | None = None,
    expected_case_count: int = DEFAULT_CASE_COUNT,
    expected_dataset_sha256: str = EXPECTED_DATASET_SHA256,
) -> dict[str, Any]:
    if not isinstance(resamples, int) or isinstance(resamples, bool) or resamples <= 0:
        raise RecheckError("resamples must be a positive integer")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise RecheckError("seed must be an integer")
    expected_source_hashes = EXPECTED_SOURCE_HASHES if expected_source_hashes is None else expected_source_hashes
    expected_policies = EXPECTED_POLICIES if expected_policies is None else expected_policies
    dataset_path = Path(dataset_path)
    fixture_path = Path(fixture_path)
    dataset, dataset_hash = _load_json(dataset_path, "dataset")
    fixture, fixture_hash = _load_json(fixture_path, "three-model fixture")
    if fixture_hash != expected_fixture_sha256:
        raise RecheckError(f"fixture hash mismatch: expected {expected_fixture_sha256}, got {fixture_hash}")
    if not isinstance(dataset, dict) or not isinstance(fixture, dict):
        raise RecheckError("dataset and fixture must be JSON objects")
    if dataset_hash != expected_dataset_sha256:
        raise RecheckError("dataset source hash mismatch")
    if fixture.get("dataset_sha256") != dataset_hash:
        raise RecheckError("fixture/dataset hash mismatch")
    if fixture.get("dataset_version") != dataset.get("dataset_version"):
        raise RecheckError("dataset version mismatch")
    cases = [case for case in dataset.get("cases", []) if case.get("split") == "test"]
    if len(cases) != expected_case_count:
        raise RecheckError(f"expected {expected_case_count} held-out test cases")
    root = dataset_path.resolve().parents[3]
    _validate_policies(root, fixture, expected_policies)
    _validate_sources(fixture, expected_source_hashes)
    records = _validate_records(fixture, cases)
    automatic_cases = [case for case in cases if case.get("explicit_model") is None]

    def run(selected_cases):
        inputs = _comparison_inputs(selected_cases, records)
        selected_dataset = {**dataset, "cases": selected_cases}
        result = build_comparison(
            selected_dataset,
            inputs["r2"], inputs["kai_standalone"], inputs["vela_standalone"],
            inputs["kai_native"], inputs["vela_native"],
            pico_decisions=inputs["pico_standalone"], pico_native_results=inputs["pico_native"],
            split="test", automatic_only=False, resamples=resamples, seed=seed,
        )
        return _quality_view(result)

    return {
        "schema_version": 1,
        "provenance": {
            "inputs_loaded": [DATASET_PATH, FIXTURE_PATH],
            "dataset_version": fixture["dataset_version"],
            "dataset_sha256": dataset_hash,
            "fixture_sha256": fixture_hash,
            "models": fixture["models"],
            "policies": fixture["policies"],
            "source_observations": fixture["sources"],
            "record_kind": fixture["record_kind"],
            "repeat_handling": fixture["repeat_handling"],
            "boundary": "Offline quality recheck only; no model, Docker, network, performance, or real backend calls.",
        },
        "overall": run(cases),
        "automatic_only": run(automatic_cases),
        "performance_status": "unknown_not_in_fixture",
    }
