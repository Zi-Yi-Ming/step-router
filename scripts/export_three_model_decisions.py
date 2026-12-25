from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = "tests/fixtures/semantic_routing/cases.json"
FLASH = "step-3.7-flash"
STEP = "step-5"
DIFFICULTIES = ("easy", "medium", "hard")
MODELS = ("kai", "vela", "pico")
IDENTITIES = {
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
SOURCE_PATHS = {
    "r2": "results/phase-4c-2/r2-test-repeat0.jsonl",
    "kai_standalone": "results/phase-4c-2/kai-test-repeat0-derived.jsonl",
    "vela_standalone": "results/phase-4c-2/vela-test-repeat0.jsonl",
    "pico_standalone": "results/phase-4c-2/pico-test-repeat0.jsonl",
    "kai_native": "results/phase-4c-2/kai-native-repeat0.jsonl",
    "vela_native": "results/phase-4c-2/vela-native-repeat0.jsonl",
    "pico_native": "results/phase-4c-2/pico-native-repeat0.jsonl",
}
DEFAULT_EXPECTED_HASHES = {
    "r2": "34cbac7ed3f7086d097e21927a35d86cdee0e9329b3aadac5f6c00eb0abb2140",
    "kai_standalone": "c5d71859835167afb23e26b7dff4992a18a8e1d6ae2a3cad148243a9a03fcad6",
    "vela_standalone": "d79248aaaa51ff9647b6039df09bf4b8e59e5aa80f19dad1de8a476547e24c0c",
    "pico_standalone": "e7d7c4acafeb8b87d167e21a337e96fde116d6f5c0aa8fa483a7c34841d22a70",
    "kai_native": "234f6b19568311c287f3c071daf34ccefb867016d0bdb5640faea31f81b5faf4",
    "vela_native": "e17f7146637d0dcb66481d5ed3830a7fdf0e7a0d833bf766fc0805feee34f9e9",
    "pico_native": "bde810d077efc5659d5ea823a1c395e5043fc2f6b21d4722514b56584791afae",
}
DEFAULT_EXPECTED_POLICIES = {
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


class ExportError(ValueError):
    """Raised when observations cannot be exported safely."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verified_bytes(root: Path, relative_path: str, expected_hash: str) -> bytes:
    path = root / relative_path
    try:
        value = path.read_bytes()
    except OSError as exc:
        raise ExportError(f"cannot read source {relative_path}: {exc}") from exc
    if hashlib.sha256(value).hexdigest() != expected_hash:
        raise ExportError(f"source hash mismatch for {relative_path}")
    return value


def _json_bytes(value: bytes, label: str) -> Any:
    try:
        return json.loads(value.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExportError(f"invalid JSON in {label}: {exc}") from exc


def _jsonl_bytes(value: bytes, label: str) -> list[dict[str, Any]]:
    rows = []
    try:
        lines = value.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise ExportError(f"invalid UTF-8 in {label}: {exc}") from exc
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ExportError(f"invalid JSON in {label}:{line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ExportError(f"{label}:{line_number}: expected an object")
        rows.append(row)
    return rows


def _index_rows(rows: list[dict[str, Any]], label: str, expected_ids: set[str]) -> dict[str, dict[str, Any]]:
    indexed = {}
    for row in rows:
        case_id = row.get("id")
        if not isinstance(case_id, str) or not case_id:
            raise ExportError(f"{label}: missing or invalid case id")
        if case_id in indexed:
            raise ExportError(f"{label}: duplicate case id {case_id}")
        if case_id not in expected_ids:
            raise ExportError(f"{label}: unknown case id {case_id}")
        if row.get("repeat_index") != 0:
            raise ExportError(f"{label}: only repeat_index 0 is supported")
        if row.get("status") != "ok":
            raise ExportError(f"{label}: {case_id} is not successful")
        indexed[case_id] = row
    missing = sorted(expected_ids - set(indexed))
    if missing:
        raise ExportError(f"{label}: missing case ids: {', '.join(missing)}")
    return indexed


def _policy_binding(root: Path, model: str, expected: dict[str, Any]) -> dict[str, Any]:
    path = root / expected["path"]
    raw = _verified_bytes(root, expected["path"], expected["sha256"])
    policy = _json_bytes(raw, expected["path"])
    if not isinstance(policy, dict) or policy.get("policy_revision") != expected["revision"]:
        raise ExportError(f"{model}: policy revision mismatch")
    policy_model = policy.get("model")
    if not isinstance(policy_model, dict) or any(policy_model.get(field) != value for field, value in IDENTITIES[model].items()):
        raise ExportError(f"{model}: policy model binding mismatch")
    mapping = policy.get("strategies", {}).get("R3", {}).get("mapping")
    if mapping != {"easy": FLASH, "medium": STEP, "hard": STEP}:
        raise ExportError(f"{model}: policy R3 mapping mismatch")
    return {
        "path": expected["path"],
        "sha256": expected["sha256"],
        "revision": expected["revision"],
        "model": IDENTITIES[model],
        "r3_mapping": mapping,
    }


def _validate_standalone_identity(model: str, row: dict[str, Any]) -> None:
    identity = IDENTITIES[model]
    if model == "kai" and row.get("record_kind") == "derived_verified_record":
        derived = row.get("derived_verified_identity") or {}
        normalized = {
            "id": derived.get("model_id"),
            "revision": derived.get("revision"),
            "model_sha256": derived.get("model_sha256"),
            "manifest_sha256": derived.get("manifest_sha256"),
        }
        if normalized != identity:
            raise ExportError(f"kai: {row.get('id')} derived identity mismatch")
        return
    for field in ("model_id", "revision", "model_sha256", "manifest_sha256"):
        observed = row.get(field)
        expected = identity["id"] if field == "model_id" else identity[field]
        if field == "model_id" and isinstance(observed, str) and "/" not in observed:
            observed = f"vllm-sr/{observed}"
        if observed != expected:
            raise ExportError(f"{model}: {row.get('id')} {field} mismatch")


def export_fixture(
    root: str | Path,
    output: str | Path,
    *,
    expected_hashes: dict[str, str],
    expected_policies: dict[str, dict[str, Any]],
    source_paths: dict[str, str] | None = None,
) -> dict[str, Any]:
    root = Path(root)
    output = Path(output)
    if set(expected_hashes) != set(SOURCE_NAMES):
        raise ExportError("expected source hash names do not match the three-model export schema")
    if set(expected_policies) != set(MODELS):
        raise ExportError("expected policy names must be kai, vela, pico")
    paths = SOURCE_PATHS if source_paths is None else source_paths
    if set(paths) != set(SOURCE_NAMES):
        raise ExportError("source path names do not match the three-model export schema")

    dataset_raw = (root / DATASET_PATH).read_bytes()
    dataset = _json_bytes(dataset_raw, DATASET_PATH)
    if not isinstance(dataset, dict) or not isinstance(dataset.get("cases"), list):
        raise ExportError("dataset must contain a cases list")
    cases = [case for case in dataset["cases"] if case.get("split") == "test"]
    case_by_id = {case["id"]: case for case in cases}
    expected_ids = set(case_by_id)
    if len(expected_ids) != len(cases):
        raise ExportError("dataset contains duplicate case ids")

    policies = {model: _policy_binding(root, model, expected_policies[model]) for model in MODELS}
    sources = {name: _jsonl_bytes(_verified_bytes(root, paths[name], expected_hashes[name]), paths[name]) for name in SOURCE_NAMES}
    indexed = {name: _index_rows(rows, name, expected_ids) for name, rows in sources.items()}

    records = []
    for case_id in sorted(expected_ids):
        case = case_by_id[case_id]
        explicit = case.get("explicit_model")
        record = {
            "case_id": case_id,
            "entry": "explicit" if explicit is not None else "automatic",
            "explicit_model": explicit,
            "r2_model": indexed["r2"][case_id].get("selected_model"),
            "r2_decision": indexed["r2"][case_id].get("selected_decision"),
        }
        if record["r2_model"] not in (FLASH, STEP):
            raise ExportError(f"r2: {case_id} invalid selected model")
        for model in MODELS:
            standalone = indexed[f"{model}_standalone"][case_id]
            native = indexed[f"{model}_native"][case_id]
            _validate_standalone_identity(model, standalone)
            difficulty = standalone.get("difficulty")
            if difficulty not in DIFFICULTIES:
                raise ExportError(f"{model}: {case_id} invalid difficulty")
            standalone_model = FLASH if difficulty == "easy" else STEP
            native_model = native.get("selected_model")
            if native_model not in (FLASH, STEP):
                raise ExportError(f"{model}: {case_id} invalid native model")
            record[f"{model}_predicted_difficulty"] = difficulty
            record[f"{model}_standalone_model"] = standalone_model
            record[f"{model}_native_model"] = native_model
            record[f"{model}_native_decision"] = native.get("selected_decision")
        if explicit is not None and (record["r2_model"] != explicit or any(record[f"{model}_native_model"] != explicit for model in MODELS)):
            raise ExportError(f"{case_id}: explicit-entry route mismatch")
        records.append(record)

    fixture = {
        "schema_version": 1,
        "dataset_version": dataset["dataset_version"],
        "dataset_sha256": hashlib.sha256(dataset_raw).hexdigest(),
        "record_kind": "predictions_not_ground_truth",
        "repeat_handling": "One repeat_index=0 prediction per held-out case; technical repeats are not independent samples.",
        "statement": "Records are model/router predictions, not ground truth. Labels are joined from cases.json only at recheck time.",
        "models": IDENTITIES,
        "policies": policies,
        "sources": {name: {"path": paths[name], "sha256": expected_hashes[name]} for name in SOURCE_NAMES},
        "records": records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(fixture, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    output.write_bytes(payload.encode("utf-8"))
    return fixture


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export sanitized three-model held-out predictions")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    output = args.output or args.root / "tests/fixtures/semantic_routing/heldout_three_model_decisions.json"
    try:
        fixture = export_fixture(
            args.root,
            output,
            expected_hashes=DEFAULT_EXPECTED_HASHES,
            expected_policies=DEFAULT_EXPECTED_POLICIES,
            source_paths=SOURCE_PATHS,
        )
    except ExportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"output": str(output), "records": len(fixture["records"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
