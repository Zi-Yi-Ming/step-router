from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from step_router.semantic_evaluation import recheck
from step_router.semantic_evaluation.recheck_cli import run_recheck_cli


def main(argv: list[str] | None = None) -> int:
    return run_recheck_cli(
        argv, ROOT, "Recheck sanitized held-out semantic routing decisions offline",
        recheck.DATASET_PATH, recheck.FIXTURE_PATH, recheck.build_report,
        lambda report: report["overall"]["case_count"], recheck.RecheckError,
        recheck.DEFAULT_RESAMPLES, recheck.DEFAULT_SEED,
    )


if __name__ == "__main__":
    raise SystemExit(main())
