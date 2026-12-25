"""One-step cache-aware lookahead policy. No network or future usage access."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

from .experiment import FLASH, RATES, STEP, Decision, price


@dataclass(frozen=True)
class LookaheadConfig:
    return_probability: float = 0.5
    cache_retention_probability: float = 0.9
    lookahead_weight: float = 1.0
    expected_output_tokens_by_model: Mapping[str, int] = field(
        default_factory=lambda: {STEP: 32, FLASH: 32}
    )
    minimum_switch_savings: float = 0.0

    def __post_init__(self) -> None:
        for name in ("return_probability", "cache_retention_probability"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        for name in ("lookahead_weight", "minimum_switch_savings"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        outputs = dict(self.expected_output_tokens_by_model)
        if set(outputs) != {STEP, FLASH}:
            raise ValueError("expected output tokens must be provided for both models")
        if any(type(value) is not int or value < 0 for value in outputs.values()):
            raise ValueError("expected output tokens must be nonnegative integers")
        object.__setattr__(self, "expected_output_tokens_by_model", outputs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "return_probability": self.return_probability,
            "cache_retention_probability": self.cache_retention_probability,
            "lookahead_weight": self.lookahead_weight,
            "expected_output_tokens_by_model": dict(self.expected_output_tokens_by_model),
            "minimum_switch_savings": self.minimum_switch_savings,
        }


@dataclass
class _ModelHistory:
    last_prompt_tokens: int | None = None
    estimated_reusable_prefix: float = 0.0
    context_growth_since_last_use: int = 0
    expected_output_tokens: int = 32
    cache_retention_probability: float = 0.9


class LookaheadState:
    """Per-session state updated only after a request completes."""

    def __init__(self, config: LookaheadConfig):
        self.config = config
        self._models = {
            model: _ModelHistory(
                expected_output_tokens=config.expected_output_tokens_by_model[model],
                cache_retention_probability=config.cache_retention_probability,
            )
            for model in (STEP, FLASH)
        }

    def observe(self, model: str, prompt_tokens: int | None) -> None:
        if model not in self._models:
            raise ValueError("unknown model")
        if prompt_tokens is None:
            return
        if type(prompt_tokens) is not int or prompt_tokens < 0:
            raise ValueError("prompt_tokens must be a nonnegative integer or None")
        history = self._models[model]
        history.last_prompt_tokens = prompt_tokens
        history.estimated_reusable_prefix = float(prompt_tokens)
        history.context_growth_since_last_use = 0

    def _prepare(self, prompt: int) -> dict[str, float]:
        expected_cached: dict[str, float] = {}
        for model, history in self._models.items():
            if history.last_prompt_tokens is None:
                history.estimated_reusable_prefix = 0.0
                history.context_growth_since_last_use = 0
            else:
                history.estimated_reusable_prefix = float(min(prompt, history.last_prompt_tokens))
                history.context_growth_since_last_use = max(0, prompt - history.last_prompt_tokens)
            expected_cached[model] = (
                history.cache_retention_probability * history.estimated_reusable_prefix
            )
        return expected_cached

    def decide(self, complexity: float, prompt: int, previous_model: str | None) -> tuple[Decision, dict[str, Any]]:
        if not isinstance(complexity, (int, float)) or isinstance(complexity, bool) or not math.isfinite(complexity) or not 0 <= complexity <= 1 or type(prompt) is not int or prompt < 1:
            raise ValueError("expected complexity in [0,1] and positive prompt")
        if previous_model not in {None, STEP, FLASH}:
            raise ValueError("unknown previous model")
        expected_cached = self._prepare(prompt)
        expected_outputs = {
            model: history.expected_output_tokens
            for model, history in self._models.items()
        }
        costs = {
            model: price(model, prompt, expected_cached[model], expected_outputs[model])
            for model in (STEP, FLASH)
        }
        details: dict[str, Any] = {
            "reason": "complexity",
            "immediate_costs": costs,
            "expected_cached_tokens": expected_cached,
            "estimated_reusable_prefix": {
                model: history.estimated_reusable_prefix
                for model, history in self._models.items()
            },
            "context_growth_since_last_use": {
                model: history.context_growth_since_last_use
                for model, history in self._models.items()
            },
            "expected_output_tokens": expected_outputs,
            "cache_retention_probability": {
                model: history.cache_retention_probability
                for model, history in self._models.items()
            },
            "stay_model": previous_model,
            "switch_model": None,
            "immediate_savings": 0.0,
            "expected_additional_uncached_tokens": 0.0,
            "future_cache_penalty": 0.0,
            "net_savings": 0.0,
            "minimum_switch_savings": self.config.minimum_switch_savings,
        }
        if complexity >= 0.7:
            return Decision(STEP, "complexity"), details
        if previous_model is None:
            best = min(costs, key=costs.get)
            details["reason"] = "cold-start"
            return Decision(best, "cold-start"), details

        stay = previous_model
        switch = FLASH if stay == STEP else STEP
        immediate_savings = costs[stay] - costs[switch]
        growth = self._models[stay].context_growth_since_last_use
        additional_uncached = self._models[stay].cache_retention_probability * growth
        cold, warm, _ = RATES[stay]
        future_cache_penalty = additional_uncached * (cold - warm) / 1_000_000
        net_savings = (
            immediate_savings
            - self.config.lookahead_weight
            * self.config.return_probability
            * future_cache_penalty
        )
        should_switch = (
            net_savings > 0
            and net_savings >= self.config.minimum_switch_savings
        )
        details.update({
            "reason": "lookahead-switch" if should_switch else "lookahead-stay",
            "switch_model": switch,
            "immediate_savings": immediate_savings,
            "expected_additional_uncached_tokens": additional_uncached,
            "future_cache_penalty": future_cache_penalty,
            "net_savings": net_savings,
        })
        return Decision(switch if should_switch else stay, details["reason"]), details
