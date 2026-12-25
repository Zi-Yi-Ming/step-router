from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from step_router.semantic_evaluation import EvaluationError, run_evaluation


def parse_strategies(value: str) -> list[str]:
    strategies = [item.strip() for item in value.split(",") if item.strip()]
    if not strategies:
        raise argparse.ArgumentTypeError("at least one strategy is required")
    return strategies


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate semantic routing R0-R4 offline.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", choices=("all", "development", "test"), default="all")
    parser.add_argument("--strategies", type=parse_strategies, default=["R0", "R1", "R2", "R3", "R4"])
    parser.add_argument("--decisions")
    parser.add_argument("--r2-results")
    parser.add_argument(
        "--policy",
        help="Frozen policy JSON; validates dataset, strategy arguments, and observation identity.",
    )
    parser.add_argument("--hybrid-mode", choices=("protect_only", "rule_simple_review", "protect_else_semantic"),
                        default="protect_only")
    parser.add_argument("--confidence-threshold", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-id", default="semantic-evaluation")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = run_evaluation(
            args.dataset,
            args.output_dir,
            split=args.split,
            strategies=args.strategies,
            decisions_path=args.decisions,
            r2_results_path=args.r2_results,
            hybrid_mode=args.hybrid_mode,
            confidence_threshold=args.confidence_threshold,
            seed=args.seed,
            dry_run=args.dry_run,
            run_id=args.run_id,
            policy_path=args.policy,
        )
    except (EvaluationError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    summary = {
        "run_id": result["run_id"],
        "dry_run": result.get("dry_run", False),
        "evaluation_mode": result["evaluation_mode"],
        "output_dir": args.output_dir,
        "strategies": result["args"]["strategies"],
        "status_counts": result.get("status_counts"),
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
