"""Reproducible offline evaluation for semantic routing strategies R0-R4."""

from .evaluator import evaluate, load_dataset, run_evaluation, select_cases, validate_dataset
from .routing import EvaluationError, route_case

__all__ = [
    "EvaluationError",
    "evaluate",
    "load_dataset",
    "route_case",
    "run_evaluation",
    "select_cases",
    "validate_dataset",
]
