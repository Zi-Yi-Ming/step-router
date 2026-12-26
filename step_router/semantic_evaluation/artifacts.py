"""Shared byte-level helpers for deterministic semantic-evaluation artifacts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from pathlib import Path, PurePosixPath
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(encoded)


def valid_hash(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def validate_sources(
    sources: Any, expected: dict[str, str], error_type: type[ValueError] = ValueError,
    names: Iterable[str] | None = None, hash_message: str = "fixture source hash mismatch for {name}",
) -> None:
    ordered = sources if names is None else tuple(names)
    if not isinstance(sources, dict) or not (
        set(sources) == set(expected) == set(ordered)
    ):
        raise error_type("fixture source set mismatch")
    for name in ordered:
        source = sources[name]
        if not isinstance(source, dict) or set(source) != {"path", "sha256"}:
            raise error_type(f"fixture source {name} must contain only path and sha256")
        path = source["path"]
        if not isinstance(path, str) or not path or "\\" in path:
            raise error_type(f"fixture source {name} path must be a relative POSIX path")
        posix = PurePosixPath(path)
        if posix.is_absolute() or ".." in posix.parts or ":" in path:
            raise error_type(f"fixture source {name} path must be repository-relative")
        if source["sha256"] != expected[name] or not valid_hash(source["sha256"]):
            raise error_type(hash_message.format(name=name))


def load_json(path: Path, label: str, error_type: type[ValueError] = ValueError) -> tuple[Any, str]:
    try:
        value = path.read_bytes()
    except OSError as exc:
        raise error_type(f"cannot read {label}: {exc}") from exc
    try:
        parsed = json.loads(value.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise error_type(f"invalid {label} JSON: {exc}") from exc
    return parsed, sha256_bytes(value)


def json_bytes(value: bytes, label: str, error_type: type[ValueError] = ValueError) -> Any:
    try:
        return json.loads(value.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise error_type(f"invalid JSON in {label}: {exc}") from exc


def jsonl_bytes(value: bytes, label: str, error_type: type[ValueError] = ValueError) -> list[dict[str, Any]]:
    rows = []
    try:
        lines = value.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise error_type(f"invalid UTF-8 in {label}: {exc}") from exc
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise error_type(f"invalid JSON in {label}:{line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise error_type(f"{label}:{line_number}: expected an object")
        rows.append(row)
    return rows


def index_rows(
    rows: list[dict[str, Any]],
    label: str,
    expected_ids: set[str],
    error_type: type[ValueError] = ValueError,
    *,
    validate: Callable[[dict[str, Any], str], None] | None = None,
) -> dict[str, dict[str, Any]]:
    indexed = {}
    for row in rows:
        value = row.get("id")
        if not isinstance(value, str) or not value:
            raise error_type(f"{label}: missing or invalid case id")
        if value in indexed:
            raise error_type(f"{label}: duplicate case id {value}")
        if value not in expected_ids:
            raise error_type(f"{label}: unknown case id {value}")
        if validate is not None:
            validate(row, value)
        indexed[value] = row
    missing = sorted(expected_ids - set(indexed))
    if missing:
        raise error_type(f"{label}: missing case ids: {', '.join(missing)}")
    return indexed


def verified_bytes(
    root: Path,
    relative_path: str,
    expected_hash: str,
    error_type: type[ValueError] = ValueError,
    *,
    detailed_hash: bool = False,
) -> bytes:
    path = root / relative_path
    try:
        value = path.read_bytes()
    except OSError as exc:
        raise error_type(f"cannot read source {relative_path}: {exc}") from exc
    actual_hash = sha256_bytes(value)
    if actual_hash != expected_hash:
        if detailed_hash:
            raise error_type(
                f"source hash mismatch for {relative_path}: expected {expected_hash}, got {actual_hash}"
            )
        raise error_type(f"source hash mismatch for {relative_path}")
    return value
