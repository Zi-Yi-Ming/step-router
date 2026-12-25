from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from step_router.semantic_evaluation.provenance import derive_verified_record

EXPECTED_IDENTITY = {
    "model_id": "vllm-sr/Decision-2.0-Kai-0.6B",
    "revision": "cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764",
    "model_sha256": "bb806f31a14d4532a1b5e00984442128f47f46cbbc68e57e7623327c81cfb983",
    "manifest_sha256": "ca7bf2cff1494a5bfc51f4271f52557da0f3ce3b6f0f6e7a2b4118cb4965e92e",
}
MATCH_FIELDS = (
    "model_sha256",
    "prompt_hash",
    "input_view",
    "question_profile",
    "difficulty",
    "confidence",
    "probabilities",
    "input_tokens",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def normalize_identity_card(card: dict[str, Any]) -> dict[str, Any]:
    identity = {
        "model_id": card.get("repo") or card.get("id"),
        "revision": card.get("revision"),
        "model_sha256": card.get("model_sha256"),
        "manifest_sha256": card.get("manifest_sha256"),
    }
    if identity != EXPECTED_IDENTITY:
        raise ValueError(f"identity card mismatch: {identity}")
    return identity


def _index_unique(rows: list[dict[str, Any]], label: str) -> dict[tuple[str, int], dict[str, Any]]:
    indexed = {}
    for row in rows:
        case_id = row.get("id")
        repeat_index = row.get("repeat_index")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(f"{label}: missing or invalid case id")
        if type(repeat_index) is not int or repeat_index < 0:
            raise ValueError(f"{label}: invalid repeat_index for {case_id}")
        key = (case_id, repeat_index)
        if key in indexed:
            raise ValueError(f"{label}: duplicate case/repeat_index {key}")
        indexed[key] = row
    return indexed


def build_derived_records(
    raw_records: list[dict[str, Any]],
    identity_card: dict[str, Any],
    supplemental_records: list[dict[str, Any]],
    *,
    source_hashes: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    required_hashes = {"raw", "identity_card", "supplemental"}
    if not required_hashes.issubset(source_hashes):
        raise ValueError(f"source_hashes must include {sorted(required_hashes)}")
    identity = normalize_identity_card(identity_card)
    raw = _index_unique(raw_records, "raw")
    supplemental = _index_unique(supplemental_records, "supplemental")
    if any(repeat != 0 for _, repeat in supplemental):
        raise ValueError("supplemental quality records must all use repeat_index=0")
    raw_zero = {case_id: row for (case_id, repeat), row in raw.items() if repeat == 0}
    supplemental_by_case = {case_id: row for (case_id, _), row in supplemental.items()}
    if set(raw_zero) != set(supplemental_by_case):
        missing = sorted(set(raw_zero) - set(supplemental_by_case))
        extra = sorted(set(supplemental_by_case) - set(raw_zero))
        raise ValueError(f"supplemental case coverage mismatch: missing={missing}, extra={extra}")

    for case_id, original in raw_zero.items():
        supplement = supplemental_by_case[case_id]
        for field in MATCH_FIELDS:
            if original.get(field) != supplement.get(field):
                raise ValueError(f"supplemental {field} mismatch for {case_id}")
        if supplement.get("revision") != identity["revision"]:
            raise ValueError(f"supplemental revision mismatch for {case_id}")

    for (case_id, repeat), row in raw.items():
        baseline = raw_zero[case_id]
        for field in ("model_sha256", "prompt_hash", "input_view", "question_profile"):
            if row.get(field) != baseline.get(field):
                raise ValueError(f"raw repeat {repeat} {field} mismatch for {case_id}")

    derived_rows = []
    for (case_id, repeat), original in raw.items():
        linkage = {
            "case_id": case_id,
            "repeat_index": repeat,
            "supplemental_quality_case_id": case_id,
            "supplemental_quality_repeat_index": 0,
            "matched_fields": list(MATCH_FIELDS),
        }
        derived_rows.append(derive_verified_record(
            original,
            identity,
            EXPECTED_IDENTITY,
            linkage=linkage,
            source_hashes=source_hashes,
        ))

    metadata = {
        "record_kind": "derived_verified_record_batch",
        "raw_record_count": len(raw_records),
        "derived_record_count": len(derived_rows),
        "repeat_zero_case_count": len(raw_zero),
        "source_hashes": dict(source_hashes),
        "matched_fields": list(MATCH_FIELDS),
        "quality_predictions_match_original_repeat_zero": True,
        "original_performance_preserved": True,
        "identity": identity,
    }
    return derived_rows, metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Derive explicitly verified Kai records without rewriting raw observations")
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--identity-card", type=Path, required=True)
    parser.add_argument("--supplemental-quality", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata-output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        card = json.loads(args.identity_card.read_text(encoding="utf-8"))
        rows, metadata = build_derived_records(
            load_jsonl(args.raw),
            card,
            load_jsonl(args.supplemental_quality),
            source_hashes={
                "raw": sha256_file(args.raw),
                "identity_card": sha256_file(args.identity_card),
                "supplemental": sha256_file(args.supplemental_quality),
            },
        )
        write_jsonl(args.output, rows)
        metadata["output_sha256"] = sha256_file(args.output)
        args.metadata_output.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"output": str(args.output), "records": len(rows), "metadata": str(args.metadata_output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
