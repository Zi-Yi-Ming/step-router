from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from step_router.semantic_evaluation.three_model_recheck import (
    DATASET_PATH,
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    FIXTURE_PATH,
    RecheckError,
    build_report,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recheck sanitized three-model held-out quality metrics offline")
    parser.add_argument("--dataset", type=Path, default=ROOT / DATASET_PATH)
    parser.add_argument("--decisions", type=Path, default=ROOT / FIXTURE_PATH)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    try:
        report = build_report(
            args.dataset,
            args.decisions,
            resamples=args.resamples,
            seed=args.seed,
        )
    except (RecheckError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    serialized = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
        print(json.dumps({"output": str(args.output), "case_count": report["overall"]["metadata"]["case_count"]}, sort_keys=True))
    else:
        sys.stdout.write(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
