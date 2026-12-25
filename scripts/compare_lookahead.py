from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from step_router.experiment import FLASH, STEP, TRACE, choose, cost_components, price
from step_router.lookahead import LookaheadConfig, LookaheadState
from step_router.settings import MODEL_SPECS

CONTEXTS = (2048, 8192, 16384, 32768, 65536)
GROWTHS = (0, 256, 1024, 4096, 8192)
RETURN_PROBABILITIES = (0.0, 0.25, 0.5, 0.75, 1.0)
RETENTION_PROBABILITIES = (0.0, 0.5, 0.9, 1.0)
OUTPUT_PAIRS = ((32, 32), (2048, 32), (32, 2048), (512, 128), (128, 512))
PREFIX_ERRORS = (-0.25, 0.0, 0.25)
OUTPUT_BIASES = (-0.5, -0.25, 0.0, 0.25, 0.5, 1.0)
POLICIES = ("A", "B", "E", "F", "G", "G0")


def simulate_policy(policy, context, growth, config, predicted_outputs, actual_outputs=None, prefix_error=0.0):
    last_prompt = {STEP: 0, FLASH: 0}
    seen = {}
    state = LookaheadState(config if policy == "G" else replace(config, lookahead_weight=0.0)) if policy in {"G", "G0"} else None
    previous = None
    total = 0.0
    models = []
    actual_outputs = actual_outputs or predicted_outputs
    for index, (complexity, _) in enumerate(TRACE):
        prompt = context + index * growth
        if policy == "A":
            model = STEP
        elif policy == "B":
            model = FLASH
        elif policy == "E":
            model = choose("E", index, prompt, {}).model
        elif policy == "F":
            model = choose("F", index, prompt, seen).model
        else:
            decision, _ = state.decide(complexity, prompt, previous)
            model = decision.model
        expected_cached = config.cache_retention_probability * min(prompt, last_prompt[model])
        total += price(model, prompt, expected_cached, actual_outputs[model])
        models.append(model)
        estimated_observation = max(0, round(prompt * (1 + prefix_error)))
        last_prompt[model] = prompt
        if policy == "F":
            seen[model] = estimated_observation
        elif policy in {"G", "G0"}:
            state.observe(model, estimated_observation)
        previous = model
    switches = sum(left != right for left, right in zip(models, models[1:]))
    return {"total_cost": total, "models": models, "switches": switches}


def run_grid():
    rows = []
    comparisons = []
    for context in CONTEXTS:
        for growth in GROWTHS:
            for return_probability in RETURN_PROBABILITIES:
                for retention in RETENTION_PROBABILITIES:
                    for step_output, flash_output in OUTPUT_PAIRS:
                        for prefix_error in PREFIX_ERRORS:
                            config = LookaheadConfig(
                                return_probability=return_probability,
                                cache_retention_probability=retention,
                                expected_output_tokens_by_model={STEP: step_output, FLASH: flash_output},
                            )
                            outputs = {STEP: step_output, FLASH: flash_output}
                            g0_config = replace(config, lookahead_weight=0.0)
                            results = {
                                policy: simulate_policy(policy, context, growth, config, outputs, prefix_error=prefix_error)
                                if policy != "G0" else simulate_policy(policy, context, growth, g0_config, outputs, prefix_error=prefix_error)
                                for policy in POLICIES
                            }
                            for policy, result in results.items():
                                rows.append({
                                    "data_kind": "simulated",
                                    "context_tokens": context,
                                    "growth_tokens": growth,
                                    "return_probability": return_probability,
                                    "cache_retention_probability": retention,
                                    "step_output_tokens": step_output,
                                    "flash_output_tokens": flash_output,
                                    "prefix_estimate_error": prefix_error,
                                    "policy": policy,
                                    "step_predicted_output_tokens": step_output,
                                    "flash_predicted_output_tokens": flash_output,
                                    "step_actual_output_tokens": step_output,
                                    "flash_actual_output_tokens": flash_output,
                                    "total_cost": result["total_cost"],
                                    "switches": result["switches"],
                                    "models": "".join("S" if model == STEP else "F" for model in result["models"]),
                                })
                            f_models = results["F"]["models"]
                            g_models = results["G"]["models"]
                            g0_models = results["G0"]["models"]
                            conservative = any(
                                complexity < 0.7 and f_model == FLASH and g_model == STEP
                                for (complexity, _), f_model, g_model in zip(TRACE, f_models, g_models)
                            )
                            comparisons.append({
                                "context_tokens": context,
                                "growth_tokens": growth,
                                "return_probability": return_probability,
                                "cache_retention_probability": retention,
                                "step_output_tokens": step_output,
                                "flash_output_tokens": flash_output,
                                "prefix_estimate_error": prefix_error,
                                "delta_g_minus_f": results["G"]["total_cost"] - results["F"]["total_cost"],
                                "delta_g_minus_g0": results["G"]["total_cost"] - results["G0"]["total_cost"],
                                "g_conservative": conservative,
                                "g_conservative_vs_g0": any(
                                    complexity < 0.7 and g0_model == FLASH and g_model == STEP
                                    for (complexity, _), g0_model, g_model in zip(TRACE, g0_models, g_models)
                                ),
                                "f_models": "".join("S" if model == STEP else "F" for model in f_models),
                                "g_models": "".join("S" if model == STEP else "F" for model in g_models),
                                "g0_models": "".join("S" if model == STEP else "F" for model in g0_models),
                            })
    return rows, comparisons


def summarize_grid(comparisons):
    def bucket(key):
        values = sorted({row[key] for row in comparisons})
        return {
            str(value): {
                "scenarios": sum(row[key] == value for row in comparisons),
                "g_cheaper": sum(row[key] == value and row["delta_g_minus_f"] < -1e-12 for row in comparisons),
                "g_equal": sum(row[key] == value and abs(row["delta_g_minus_f"]) <= 1e-12 for row in comparisons),
                "g_more_expensive": sum(row[key] == value and row["delta_g_minus_f"] > 1e-12 for row in comparisons),
                "g_conservative": sum(row[key] == value and row["g_conservative"] for row in comparisons),
                "mean_delta_g_minus_f": sum(row["delta_g_minus_f"] for row in comparisons if row[key] == value) / max(1, sum(row[key] == value for row in comparisons)),
            }
            for value in values
        }

    def g0_bucket(key):
        values = sorted({row[key] for row in comparisons})
        return {
            str(value): {
                "scenarios": sum(row[key] == value for row in comparisons),
                "g_cheaper": sum(row[key] == value and row["delta_g_minus_g0"] < -1e-12 for row in comparisons),
                "g_equal": sum(row[key] == value and abs(row["delta_g_minus_g0"]) <= 1e-12 for row in comparisons),
                "g_more_expensive": sum(row[key] == value and row["delta_g_minus_g0"] > 1e-12 for row in comparisons),
                "g_conservative": sum(row[key] == value and row["g_conservative_vs_g0"] for row in comparisons),
                "mean_delta_g_minus_g0": sum(row["delta_g_minus_g0"] for row in comparisons if row[key] == value) / max(1, sum(row[key] == value for row in comparisons)),
            }
            for value in values
        }

    return {
        "data_kind": "simulated",
        "scenarios": len(comparisons),
        "g_cheaper_than_f": sum(row["delta_g_minus_f"] < -1e-12 for row in comparisons),
        "g_equal_to_f": sum(abs(row["delta_g_minus_f"]) <= 1e-12 for row in comparisons),
        "g_more_expensive_than_f": sum(row["delta_g_minus_f"] > 1e-12 for row in comparisons),
        "g_conservative_scenarios": sum(row["g_conservative"] for row in comparisons),
        "mean_delta_g_minus_f": sum(row["delta_g_minus_f"] for row in comparisons) / len(comparisons),
        "by_growth_tokens": bucket("growth_tokens"),
        "by_context_tokens": bucket("context_tokens"),
        "by_return_probability": bucket("return_probability"),
        "by_cache_retention_probability": bucket("cache_retention_probability"),
        "by_prefix_estimate_error": bucket("prefix_estimate_error"),
        "by_output_pair": {
            f"{step}/{flash}": {
                "scenarios": sum(row["step_output_tokens"] == step and row["flash_output_tokens"] == flash for row in comparisons),
                "g_cheaper": sum(row["step_output_tokens"] == step and row["flash_output_tokens"] == flash and row["delta_g_minus_f"] < -1e-12 for row in comparisons),
                "g_equal": sum(row["step_output_tokens"] == step and row["flash_output_tokens"] == flash and abs(row["delta_g_minus_f"]) <= 1e-12 for row in comparisons),
                "g_more_expensive": sum(row["step_output_tokens"] == step and row["flash_output_tokens"] == flash and row["delta_g_minus_f"] > 1e-12 for row in comparisons),
                "g_conservative": sum(row["step_output_tokens"] == step and row["flash_output_tokens"] == flash and row["g_conservative"] for row in comparisons),
                "mean_delta_g_minus_f": sum(row["delta_g_minus_f"] for row in comparisons if row["step_output_tokens"] == step and row["flash_output_tokens"] == flash) / max(1, sum(row["step_output_tokens"] == step and row["flash_output_tokens"] == flash for row in comparisons)),
            }
            for step, flash in OUTPUT_PAIRS
        },
        "g_vs_g0": {
            "cheaper": sum(row["delta_g_minus_g0"] < -1e-12 for row in comparisons),
            "equal": sum(abs(row["delta_g_minus_g0"]) <= 1e-12 for row in comparisons),
            "more_expensive": sum(row["delta_g_minus_g0"] > 1e-12 for row in comparisons),
            "conservative_scenarios": sum(row["g_conservative_vs_g0"] for row in comparisons),
            "mean_delta_g_minus_g0": sum(row["delta_g_minus_g0"] for row in comparisons) / len(comparisons),
            "by_growth_tokens": g0_bucket("growth_tokens"),
            "by_context_tokens": g0_bucket("context_tokens"),
            "by_return_probability": g0_bucket("return_probability"),
            "by_cache_retention_probability": g0_bucket("cache_retention_probability"),
            "by_prefix_estimate_error": g0_bucket("prefix_estimate_error"),
            "by_output_pair": {
                f"{step}/{flash}": {
                    "scenarios": sum(row["step_output_tokens"] == step and row["flash_output_tokens"] == flash for row in comparisons),
                    "g_cheaper": sum(row["step_output_tokens"] == step and row["flash_output_tokens"] == flash and row["delta_g_minus_g0"] < -1e-12 for row in comparisons),
                    "g_equal": sum(row["step_output_tokens"] == step and row["flash_output_tokens"] == flash and abs(row["delta_g_minus_g0"]) <= 1e-12 for row in comparisons),
                    "g_more_expensive": sum(row["step_output_tokens"] == step and row["flash_output_tokens"] == flash and row["delta_g_minus_g0"] > 1e-12 for row in comparisons),
                    "g_conservative": sum(row["step_output_tokens"] == step and row["flash_output_tokens"] == flash and row["g_conservative_vs_g0"] for row in comparisons),
                    "mean_delta_g_minus_g0": sum(row["delta_g_minus_g0"] for row in comparisons if row["step_output_tokens"] == step and row["flash_output_tokens"] == flash) / max(1, sum(row["step_output_tokens"] == step and row["flash_output_tokens"] == flash for row in comparisons)),
                }
                for step, flash in OUTPUT_PAIRS
            },
        },
    }


def run_output_bias_grid():
    rows = []
    comparisons = []
    for bias in OUTPUT_BIASES:
        for context in CONTEXTS:
            for growth in GROWTHS:
                for return_probability in RETURN_PROBABILITIES:
                    for retention in RETENTION_PROBABILITIES:
                        for step_output, flash_output in OUTPUT_PAIRS:
                            for prefix_error in PREFIX_ERRORS:
                                config = LookaheadConfig(
                                    return_probability=return_probability,
                                    cache_retention_probability=retention,
                                    expected_output_tokens_by_model={STEP: step_output, FLASH: flash_output},
                                )
                                predicted = {STEP: step_output, FLASH: flash_output}
                                actual = {
                                    STEP: max(0, round(step_output * (1 + bias))),
                                    FLASH: max(0, round(flash_output * (1 + bias))),
                                }
                                g0_config = replace(config, lookahead_weight=0.0)
                                results = {
                                    policy: simulate_policy(policy, context, growth, config, predicted, actual, prefix_error=prefix_error)
                                    if policy != "G0" else simulate_policy(policy, context, growth, g0_config, predicted, actual, prefix_error=prefix_error)
                                    for policy in POLICIES
                                }
                                for policy, result in results.items():
                                    rows.append({
                                        "data_kind": "simulated",
                                        "output_prediction_bias": bias,
                                        "context_tokens": context,
                                        "growth_tokens": growth,
                                        "return_probability": return_probability,
                                        "cache_retention_probability": retention,
                                        "step_output_tokens": step_output,
                                        "flash_output_tokens": flash_output,
                                        "prefix_estimate_error": prefix_error,
                                        "policy": policy,
                                        "step_predicted_output_tokens": step_output,
                                        "flash_predicted_output_tokens": flash_output,
                                        "step_actual_output_tokens": actual[STEP],
                                        "flash_actual_output_tokens": actual[FLASH],
                                        "total_cost": result["total_cost"],
                                        "switches": result["switches"],
                                        "models": "".join("S" if model == STEP else "F" for model in result["models"]),
                                    })
                                comparisons.append({
                                    "output_prediction_bias": bias,
                                    "delta_g_minus_f": results["G"]["total_cost"] - results["F"]["total_cost"],
                                    "delta_g_minus_g0": results["G"]["total_cost"] - results["G0"]["total_cost"],
                                })
    return rows, comparisons


def summarize_output_bias(comparisons):
    return {
        "data_kind": "simulated",
        "scenarios": len(comparisons),
        "by_output_prediction_bias": {
            str(bias): {
                "scenarios": sum(row["output_prediction_bias"] == bias for row in comparisons),
                "g_cheaper_than_f": sum(row["output_prediction_bias"] == bias and row["delta_g_minus_f"] < -1e-12 for row in comparisons),
                "g_equal_to_f": sum(row["output_prediction_bias"] == bias and abs(row["delta_g_minus_f"]) <= 1e-12 for row in comparisons),
                "g_more_expensive_than_f": sum(row["output_prediction_bias"] == bias and row["delta_g_minus_f"] > 1e-12 for row in comparisons),
                "g_cheaper_than_g0": sum(row["output_prediction_bias"] == bias and row["delta_g_minus_g0"] < -1e-12 for row in comparisons),
                "g_equal_to_g0": sum(row["output_prediction_bias"] == bias and abs(row["delta_g_minus_g0"]) <= 1e-12 for row in comparisons),
                "g_more_expensive_than_g0": sum(row["output_prediction_bias"] == bias and row["delta_g_minus_g0"] > 1e-12 for row in comparisons),
                "mean_delta_g_minus_f": sum(row["delta_g_minus_f"] for row in comparisons if row["output_prediction_bias"] == bias) / max(1, sum(row["output_prediction_bias"] == bias for row in comparisons)),
                "mean_delta_g_minus_g0": sum(row["delta_g_minus_g0"] for row in comparisons if row["output_prediction_bias"] == bias) / max(1, sum(row["output_prediction_bias"] == bias for row in comparisons)),
            }
            for bias in OUTPUT_BIASES
        },
    }


def replay_run(path):
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    metadata_path = path.parent / "run.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    input_run_ids = {
        row.get("run_id") for row in records
        if isinstance(row.get("run_id"), str) and row.get("run_id")
    }
    observed = []
    counterfactual = []
    for row in records:
        model = _logical_model(row)
        prompt = row.get("prompt_tokens")
        cached = row.get("cached_tokens")
        output = row.get("completion_tokens")
        cost_status, cost_reason, components = _historical_cost(row, model, prompt, cached, output)
        if row.get("mock") or row.get("observed") is False:
            data_kind = "mock"
        elif row.get("ok"):
            data_kind = "successful_observed"
        else:
            data_kind = "failed_observed"
        observed.append({
            "data_kind": data_kind,
            "run_id": row.get("run_id"),
            "group": row.get("group"),
            "repeat": row.get("repeat", 0),
            "turn": row.get("turn"),
            "model": row.get("model"),
            "model_key": row.get("model_key"),
            "cost_status": cost_status,
            "cost_reason": cost_reason,
            "eligible_for_policy_metrics": data_kind == "successful_observed",
            **components,
        })
        if data_kind == "successful_observed" and row.get("turn") == 3:
            cf_status, cf_reason, cf = _historical_cost(row, model, prompt, cached, 32)
            if cf_status == "observed":
                cf_status = "estimated"
                cf_reason = "fixed_32_output_counterfactual"
            counterfactual.append({
                "data_kind": "counterfactual_estimate",
                "run_id": row.get("run_id"),
                "group": row.get("group"),
                "repeat": row.get("repeat", 0),
                "turn": row.get("turn"),
                "model": row.get("model"),
                "model_key": row.get("model_key"),
                "cost_status": cf_status,
                "cost_reason": cf_reason,
                **cf,
            })
    replay = []
    sequences: dict[tuple[Any, Any, Any], list[dict[str, Any]]] = {}
    for row in records:
        key = (row.get("run_id"), row.get("group"), row.get("repeat", 0))
        sequences.setdefault(key, []).append(row)
    for (run_id, group, repeat), sequence in sequences.items():
        sequence.sort(key=lambda row: row.get("turn", 0))
        sequence_metadata = _metadata_for_run(metadata, run_id, input_run_ids)
        history_mode = _history_mode(sequence_metadata)
        g_config, g_config_source = _saved_lookahead_config(sequence_metadata)
        prefix_ids = [row.get("prefix_id") for row in sequence]
        prefix_valid = bool(prefix_ids) and all(
            isinstance(value, str) and bool(value) and value == value.strip()
            for value in prefix_ids
        ) and len(set(prefix_ids)) == 1
        prefix_id = prefix_ids[0] if prefix_valid else None
        f_seen: dict[str, int] = {}
        g_state = LookaheadState(g_config)
        g_previous = None
        f_diverged = False
        g_diverged = False
        f_prompt_estimate = None
        g_prompt_estimate = None
        for row in sequence:
            index = row.get("turn", 1) - 1
            actual_model = row.get("model_key")
            for policy in ("F", "G"):
                diverged = f_diverged if policy == "F" else g_diverged
                previous_estimate = f_prompt_estimate if policy == "F" else g_prompt_estimate
                if not prefix_valid:
                    prompt_estimate = None
                    prompt_source = "unavailable_prefix_id_mismatch"
                elif not diverged:
                    prompt_estimate = row.get("estimated_input_tokens")
                    prompt_source = "historical_pre_decision"
                elif history_mode == "fixed" and type(row.get("estimated_input_delta_tokens")) is int and previous_estimate is not None:
                    prompt_estimate = previous_estimate + row["estimated_input_delta_tokens"]
                    prompt_source = "estimated_independent_increment"
                else:
                    prompt_estimate = None
                    prompt_source = "unavailable_after_divergence"
                decision = None
                expected_cached = None
                policy_expected_output_tokens = None
                estimated_policy_cost = None
                estimated_cost = None
                decision_status = "unavailable"
                if prompt_estimate is not None:
                    if policy == "F":
                        decision = choose("F", index, prompt_estimate, f_seen)
                        expected_cached = min(prompt_estimate, f_seen.get(decision.model, 0))
                        policy_expected_output_tokens = 32
                        estimated_policy_cost = price(decision.model, prompt_estimate, expected_cached, 32)
                    else:
                        decision, details = g_state.decide(TRACE[index][0], prompt_estimate, g_previous)
                        expected_cached = details["expected_cached_tokens"][decision.model]
                        policy_expected_output_tokens = g_config.expected_output_tokens_by_model[decision.model]
                        estimated_policy_cost = details["immediate_costs"][decision.model]
                    estimated_cost = price(decision.model, prompt_estimate, expected_cached, 32)
                    decision_status = "estimated"
                key = "step5" if decision is not None and decision.model == STEP else "step37-flash" if decision is not None else None
                matched = key is not None and key == actual_model
                observed_usable = (
                    matched
                    and type(row.get("prompt_tokens")) is int
                    and row["prompt_tokens"] >= 0
                    and bool(row.get("ok"))
                )
                if decision is None:
                    state_update_source = "unavailable"
                elif observed_usable:
                    state_update_source = "mock" if row.get("mock") else "observed"
                elif matched and row.get("ok"):
                    state_update_source = "estimated_missing_usage"
                elif matched and not row.get("ok"):
                    state_update_source = "estimated_failed_observed_unused"
                else:
                    state_update_source = "estimated_at_divergence" if not diverged else prompt_source
                replay.append({
                    "data_kind": "counterfactual_estimate",
                    "estimate_kind": "policy_replay",
                    "run_id": run_id,
                    "group": group,
                    "repeat": repeat,
                    "turn": row.get("turn"),
                    "prefix_id": prefix_id,
                    "prefix_valid": prefix_valid,
                    "history_mode": history_mode,
                    "lookahead_config_source": g_config_source,
                    "policy": policy,
                    "actual_model": actual_model,
                    "replay_model": key,
                    "prompt_estimate": prompt_estimate,
                    "prompt_estimate_source": prompt_source,
                    "expected_cached_estimate": expected_cached,
                    "policy_expected_output_tokens": policy_expected_output_tokens,
                    "estimated_policy_cost": estimated_policy_cost,
                    "fixed_control_output_tokens": 32,
                    "estimated_cost_32_output": estimated_cost,
                    "state_update_source": state_update_source,
                    "decision_status": decision_status,
                    "diverged": diverged or not matched,
                })
                if decision is not None:
                    if observed_usable:
                        observed_prompt = row["prompt_tokens"]
                    elif not matched:
                        observed_prompt = prompt_estimate
                    else:
                        observed_prompt = None
                    if policy == "F":
                        if observed_prompt is not None:
                            f_seen[decision.model] = observed_prompt
                        f_prompt_estimate = prompt_estimate
                        f_diverged = f_diverged or not matched
                    else:
                        if observed_prompt is not None:
                            g_state.observe(decision.model, observed_prompt)
                        g_previous = decision.model
                        g_prompt_estimate = prompt_estimate
                        g_diverged = g_diverged or not matched
    return observed, counterfactual, replay


def _metadata_for_run(metadata, run_id, input_run_ids):
    if "run_id" in metadata:
        metadata_run_id = metadata.get("run_id")
        return metadata if isinstance(metadata_run_id, str) and metadata_run_id == run_id else {}
    if len(input_run_ids) == 1 and run_id in input_run_ids:
        return metadata
    return {}


def _history_mode(metadata):
    history_mode = metadata.get("history_mode")
    if not isinstance(history_mode, str) or history_mode not in {"model", "fixed"}:
        return None
    return history_mode


def _saved_lookahead_config(metadata):
    raw = metadata.get("lookahead")
    if raw is None:
        return LookaheadConfig(), "default"
    if not isinstance(raw, dict):
        raise ValueError("saved lookahead configuration must be an object")
    try:
        return LookaheadConfig(**raw), "recorded"
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid saved lookahead configuration: {exc}") from exc


def _logical_model(row):
    key = row.get("model_key")
    if key in {"step5", "step37-flash"}:
        return STEP if key == "step5" else FLASH
    candidate = row.get("model")
    for spec in MODEL_SPECS.values():
        if candidate in {spec["model_id"], spec["router_model"], spec["selected_model"]}:
            return STEP if spec["model_id"] == STEP else FLASH
    return None


def _historical_cost(row, model, prompt, cached, output):
    if row.get("mock") or row.get("observed") is False:
        return "unavailable", "mock_not_provider_observation", {"cached_input": None, "uncached_input": None, "output": None, "total": None}
    if model is None:
        return "unavailable", "unknown_logical_model", {"cached_input": None, "uncached_input": None, "output": None, "total": None}
    if any(type(value) is not int or value < 0 for value in (prompt, cached, output)) or cached > prompt:
        return "unavailable", "missing_or_invalid_usage", {"cached_input": None, "uncached_input": None, "output": None, "total": None}
    return "observed", None, cost_components(model, prompt, cached, output)


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline lookahead comparison and historical replay")
    subparsers = parser.add_subparsers(dest="command", required=True)
    grid = subparsers.add_parser("grid")
    grid.add_argument("--out", type=Path)
    output_bias = subparsers.add_parser("output-bias")
    output_bias.add_argument("--out", type=Path)
    replay = subparsers.add_parser("replay")
    replay.add_argument("run", type=Path)
    replay.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.command == "grid":
        rows, comparisons = run_grid()
        summary = summarize_grid(comparisons)
        if args.out:
            write_csv(args.out, rows)
        print(json.dumps(summary, indent=2, allow_nan=False))
        return 0
    if args.command == "output-bias":
        rows, comparisons = run_output_bias_grid()
        summary = summarize_output_bias(comparisons)
        if args.out:
            write_csv(args.out, rows)
        print(json.dumps(summary, indent=2, allow_nan=False))
        return 0
    observed, counterfactual, replay_rows = replay_run(args.run)
    if args.out:
        write_csv(args.out, observed + counterfactual + replay_rows)
    print(json.dumps({
        "data_kind": "mixed_historical_observed_and_counterfactual",
        "observed": observed,
        "counterfactual_output_32": counterfactual,
        "policy_replay": replay_rows,
    }, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
