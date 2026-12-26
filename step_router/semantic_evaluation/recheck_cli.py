"""Shared command-line plumbing for offline recheck reports."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any


def run_recheck_cli(
    argv: list[str] | None, root: Path, description: str,
    dataset_path: str | Path, fixture_path: str | Path,
    build_report: Callable[..., dict[str, Any]], case_count: Callable[[dict[str, Any]], Any],
    error_type: type[ValueError], default_resamples: int, default_seed: int,
) -> int:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", type=Path, default=root / dataset_path)
    parser.add_argument("--decisions", type=Path, default=root / fixture_path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resamples", type=int, default=default_resamples)
    parser.add_argument("--seed", type=int, default=default_seed)
    args = parser.parse_args(argv)
    try:
        report = build_report(
            args.dataset,
            args.decisions,
            resamples=args.resamples,
            seed=args.seed,
        )
    except (error_type, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    serialized = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
        print(json.dumps({"output": str(args.output), "case_count": case_count(report)}, sort_keys=True))
    else:
        sys.stdout.write(serialized)
    return 0
