from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FLASH = "step-3.7-flash"
STEP = "step-5"
DIFFICULTIES = ("easy", "medium", "hard")
STRATEGIES = ("R0", "R1", "R2", "R3", "R4")
SOURCE_PATHS = {
    "dataset": "tests/fixtures/semantic_routing/cases.json",
    "r2": "results/semantic-evaluation-20261225-baseline/native/r2-test.jsonl",
    "predictions": "results/semantic-evaluation-20261225-final/predictions.jsonl",
    "native": "results/semantic-evaluation-20261225-final/semantic-native-test-run1/r2-native.jsonl",
    "kai": "results/semantic-evaluation-20261225-final/kai-test/decisions.jsonl",
}
POLICY_PATH = "config/semantic-routing-policy.json"
DEFAULT_EXPECTED_HASHES = {
    "dataset": "e8fb09100fe02f4b40266e1a0b8e6c520b361be44e15702ee96ce304379a87d7",
    "r2": "7f93de1f3c1ba42ab7c6f5a1f0be3ca8cf65fd0018db0e371cc9f5305642e700",
    "predictions": "87dd8b23418e6d92d9fe2dfa013420aee72d6e47fd7826c2ee19277385759d48",
    "native": "60119c07a02aeea510f9f204c40a21a682308416f422ab474229204376584589",
    "kai": "3714944ea85e9a83ae162b183c2b4f863c3c0cb96dec38cf52c8d75dc616a847",
}
DEFAULT_EXPECTED_POLICY = {
    "revision": "phase-4c-1-v1.1",
    "sha256": "2f5f1518adfc2a9ab2025f896b74dc839525012dfb4f32a8ddb586b437f1162a",
    "model": {
        "id": "vllm-sr/Decision-2.0-Kai-0.6B",
        "revision": "cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764",
        "model_sha256": "bb806f31a14d4532a1b5e00984442128f47f46cbbc68e57e7623327c81cfb983",
    },
    "dataset_version": "semantic-routing-synthetic-v1",
}


class ExportError(ValueError):
    """Raised when recorded observations cannot be exported safely."""


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _verified_bytes(root: Path, relative_path: str, expected_hash: str) -> bytes:
    path = root / relative_path
    try:
        value = path.read_bytes()
    except OSError as exc:
        raise ExportError(f"cannot read source {relative_path}: {exc}") from exc
    actual_hash = sha256_bytes(value)
    if actual_hash != expected_hash:
        raise ExportError(
            f"source hash mismatch for {relative_path}: expected {expected_hash}, got {actual_hash}"
        )
    return value


def _json_bytes(value: bytes, relative_path: str) -> Any:
    try:
        return json.loads(value.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExportError(f"invalid JSON in {relative_path}: {exc}") from exc


def _jsonl_bytes(value: bytes, relative_path: str) -> list[dict[str, Any]]:
    rows = []
    try:
        lines = value.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise ExportError(f"invalid UTF-8 in {relative_path}: {exc}") from exc
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ExportError(f"invalid JSON in {relative_path}:{line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ExportError(f"{relative_path}:{line_number}: expected an object")
        rows.append(row)
    return rows


def _record_id(row: dict[str, Any], source: str, *, prediction: bool = False) -> str:
    value = row.get("case", {}).get("id") if prediction else row.get("id")
    if not isinstance(value, str) or not value:
        raise ExportError(f"{source}: missing or invalid case id")
    return value


def _index_rows(rows: list[dict[str, Any]], source: str, expected_ids: set[str],
                *, prediction: bool = False) -> dict[str, dict[str, Any]]:
    indexed = {}
    for row in rows:
        case_id = _record_id(row, source, prediction=prediction)
        if case_id in indexed:
            raise ExportError(f"{source}: duplicate case id {case_id}")
        if case_id not in expected_ids:
            raise ExportError(f"{source}: unknown case id {case_id}")
        indexed[case_id] = row
    missing = sorted(expected_ids - set(indexed))
    if missing:
        raise ExportError(f"{source}: missing case ids: {', '.join(missing)}")
    return indexed


def _require_model(value: Any, context: str) -> str:
    if value not in (FLASH, STEP):
        raise ExportError(f"{context}: invalid selected model")
    return value


def _validate_repeat(row: dict[str, Any], context: str) -> None:
    if row.get("repeat_index") != 0:
        raise ExportError(f"{context}: only repeat_index 0 is supported")


def _policy_binding(policy: dict[str, Any], expected: dict[str, Any], policy_hash: str) -> dict[str, Any]:
    if policy.get("policy_revision") != expected["revision"]:
        raise ExportError("frozen policy revision mismatch")
    model = policy.get("model")
    if not isinstance(model, dict) or any(model.get(key) != value for key, value in expected["model"].items()):
        raise ExportError("frozen policy model binding mismatch")
    if policy.get("dataset", {}).get("version") != expected["dataset_version"]:
        raise ExportError("frozen policy dataset binding mismatch")
    try:
        mapping = policy["strategies"]["R3"]["mapping"]
        r4 = policy["strategies"]["R4"]
    except KeyError as exc:
        raise ExportError(f"frozen policy is missing strategy metadata: {exc}") from exc
    required_mapping = {"easy": FLASH, "medium": STEP, "hard": STEP}
    if mapping != required_mapping:
        raise ExportError("frozen policy R3 mapping mismatch")
    if r4.get("mode") != "protect_only":
        raise ExportError("frozen policy R4 mode mismatch")
    protected_fields = ["explicit_model", "requires_history", "active_tool_loop"]
    if r4.get("protected_fields") != protected_fields:
        raise ExportError("frozen policy R4 protection fields mismatch")
    return {
        "path": POLICY_PATH,
        "revision": expected["revision"],
        "sha256": policy_hash,
        "dataset_version": expected["dataset_version"],
        "model": dict(expected["model"]),
        "r3_mapping": required_mapping,
        "r4_mode": "protect_only",
        "r4_protected_fields": protected_fields,
    }


def export_fixture(
    root: str | Path,
    output: str | Path,
    *,
    expected_hashes: dict[str, str] | None = None,
    expected_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export only sanitized held-out predictions from hash-verified observations."""
    root = Path(root)
    output = Path(output)
    expected_hashes = DEFAULT_EXPECTED_HASHES if expected_hashes is None else expected_hashes
    expected_policy = DEFAULT_EXPECTED_POLICY if expected_policy is None else expected_policy
    if set(expected_hashes) != set(SOURCE_PATHS):
        raise ExportError("expected source hash names do not match the export schema")

    raw = {
        name: _verified_bytes(root, path, expected_hashes[name])
        for name, path in SOURCE_PATHS.items()
    }
    policy_bytes = _verified_bytes(root, POLICY_PATH, expected_policy["sha256"])
    policy = _json_bytes(policy_bytes, POLICY_PATH)
    if not isinstance(policy, dict):
        raise ExportError("frozen policy must be a JSON object")
    policy_hash = sha256_bytes(policy_bytes)
    binding = _policy_binding(policy, expected_policy, policy_hash)

    dataset = _json_bytes(raw["dataset"], SOURCE_PATHS["dataset"])
    if not isinstance(dataset, dict) or not isinstance(dataset.get("cases"), list):
        raise ExportError("dataset must contain a cases list")
    if dataset.get("dataset_version") != expected_policy["dataset_version"]:
        raise ExportError("dataset version mismatch")
    all_ids = [case.get("id") for case in dataset["cases"] if isinstance(case, dict)]
    if any(not isinstance(case_id, str) or not case_id for case_id in all_ids):
        raise ExportError("dataset contains a missing or invalid case id")
    if len(all_ids) != len(set(all_ids)):
        raise ExportError("dataset contains duplicate case ids")
    cases = [case for case in dataset["cases"] if case.get("split") == "test"]
    if not cases:
        raise ExportError("dataset has no held-out test cases")
    case_by_id = {case["id"]: case for case in cases}
    expected_ids = set(case_by_id)

    r2 = _index_rows(_jsonl_bytes(raw["r2"], SOURCE_PATHS["r2"]), "r2", expected_ids)
    native = _index_rows(_jsonl_bytes(raw["native"], SOURCE_PATHS["native"]), "native", expected_ids)
    kai = _index_rows(_jsonl_bytes(raw["kai"], SOURCE_PATHS["kai"]), "kai", expected_ids)
    prediction_rows = _jsonl_bytes(raw["predictions"], SOURCE_PATHS["predictions"])
    predictions = {strategy: {} for strategy in STRATEGIES}
    for row in prediction_rows:
        strategy = row.get("strategy")
        if strategy not in predictions:
            raise ExportError(f"predictions: unknown strategy {strategy!r}")
        case_id = _record_id(row, "predictions", prediction=True)
        if case_id not in expected_ids:
            raise ExportError(f"predictions: unknown case id {case_id}")
        if case_id in predictions[strategy]:
            raise ExportError(f"predictions: duplicate {strategy} case id {case_id}")
        predictions[strategy][case_id] = row
    for strategy in STRATEGIES:
        missing = sorted(expected_ids - set(predictions[strategy]))
        if missing:
            raise ExportError(f"predictions: missing {strategy} case ids: {', '.join(missing)}")

    records = []
    for case_id in sorted(expected_ids):
        case = case_by_id[case_id]
        explicit_model = case.get("explicit_model")
        if explicit_model is not None:
            _require_model(explicit_model, f"{case_id}.explicit_model")
        for source, row in (("r2", r2[case_id]), ("native", native[case_id]), ("kai", kai[case_id])):
            if row.get("status") != "ok":
                raise ExportError(f"{source}: {case_id} is not a successful observation")
            _validate_repeat(row, f"{source}: {case_id}")
        for strategy in STRATEGIES:
            if predictions[strategy][case_id].get("status") != "ok":
                raise ExportError(f"predictions: {strategy} {case_id} is not successful")

        difficulty = kai[case_id].get("difficulty")
        if difficulty not in DIFFICULTIES:
            raise ExportError(f"kai: {case_id} has invalid difficulty")
        observed_model = {
            "id": kai[case_id].get("model_id"),
            "revision": kai[case_id].get("revision"),
            "model_sha256": kai[case_id].get("model_sha256"),
        }
        if observed_model != expected_policy["model"]:
            raise ExportError(f"kai: {case_id} model binding mismatch")
        r2_model = _require_model(r2[case_id].get("selected_model"), f"r2: {case_id}")
        native_model = _require_model(native[case_id].get("selected_model"), f"native: {case_id}")
        r3_model = _require_model(predictions["R3"][case_id].get("selected_model"), f"R3: {case_id}")
        r4_model = _require_model(predictions["R4"][case_id].get("selected_model"), f"R4: {case_id}")
        expected_r2 = _require_model(predictions["R2"][case_id].get("selected_model"), f"R2: {case_id}")
        if expected_r2 != r2_model:
            raise ExportError(f"inconsistent R2 route for {case_id}")
        expected_r3 = binding["r3_mapping"][difficulty]
        if r3_model != expected_r3:
            raise ExportError(f"inconsistent R3 route for {case_id}")
        if explicit_model is not None:
            expected_r4 = explicit_model
            protection_reason = "protected_explicit_model"
        elif case.get("requires_history"):
            expected_r4 = STEP
            protection_reason = "protected_requires_history"
        elif case.get("active_tool_loop"):
            expected_r4 = STEP
            protection_reason = "protected_active_tool_loop"
        else:
            expected_r4 = expected_r3
            protection_reason = "semantic_difficulty_mapping"
        if r4_model != expected_r4:
            raise ExportError(f"inconsistent R4 route for {case_id}")
        if predictions["R4"][case_id].get("reason") != protection_reason:
            raise ExportError(f"inconsistent R4 protection reason for {case_id}")
        if explicit_model is not None and (r2_model != explicit_model or native_model != explicit_model):
            raise ExportError(f"inconsistent explicit-entry route for {case_id}")
        for strategy, expected_model in (("R0", STEP), ("R1", FLASH)):
            if predictions[strategy][case_id].get("selected_model") != expected_model:
                raise ExportError(f"inconsistent fixed route for {case_id}")

        records.append({
            "case_id": case_id,
            "entry": "explicit" if explicit_model is not None else "automatic",
            "explicit_model": explicit_model,
            "r2_model": r2_model,
            "r3_model": r3_model,
            "r4_model": r4_model,
            "native_model": native_model,
            "kai_predicted_difficulty": difficulty,
            "r2_decision": r2[case_id].get("selected_decision"),
            "native_decision": native[case_id].get("selected_decision"),
            "r4_protection_reason": protection_reason,
        })

    fixture = {
        "schema_version": 1,
        "dataset_version": dataset["dataset_version"],
        "dataset_sha256": expected_hashes["dataset"],
        "model": dict(expected_policy["model"]),
        "policy": binding,
        "sources": {
            name: {"path": path, "sha256": expected_hashes[name]}
            for name, path in SOURCE_PATHS.items()
        },
        "repeat_handling": (
            "One repeat_index=0 prediction per held-out case; technical repeats are not independent samples."
        ),
        "record_kind": "predictions_not_ground_truth",
        "statement": (
            "Records are model/router predictions, not ground truth. Labels are joined from cases.json only at recheck time."
        ),
        "records": records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(fixture, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    output.write_bytes(payload.encode("utf-8"))
    return fixture


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export sanitized held-out semantic routing predictions")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    output = args.output or args.root / "tests/fixtures/semantic_routing/heldout_decisions.json"
    try:
        fixture = export_fixture(args.root, output)
    except ExportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"output": str(output), "records": len(fixture["records"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
