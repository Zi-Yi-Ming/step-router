from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from step_router.semantic_evaluation import three_model_recheck
from step_router.semantic_evaluation.recheck_cli import run_recheck_cli


def main(argv: list[str] | None = None) -> int:
    return run_recheck_cli(
        argv, ROOT, "Recheck sanitized three-model held-out quality metrics offline",
        three_model_recheck.DATASET_PATH, three_model_recheck.FIXTURE_PATH,
        three_model_recheck.build_report,
        lambda report: report["overall"]["metadata"]["case_count"],
        three_model_recheck.RecheckError, three_model_recheck.DEFAULT_RESAMPLES,
        three_model_recheck.DEFAULT_SEED,
    )


if __name__ == "__main__":
    raise SystemExit(main())
