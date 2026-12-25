from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from step_router.experiment import FLASH, STEP, TRACE, choose, cost_components, price
from step_router.lookahead import LookaheadConfig, LookaheadState

CONTEXTS = (2048, 8192, 16384, 32768, 65536)
GROWTHS = (0, 256, 1024, 4096, 8192)
RETURN_PROBABILITIES = (0.0, 0.25, 0.5, 0.75, 1.0)
RETENTION_PROBABILITIES = (0.0, 0.5, 0.9, 1.0)
OUTPUT_PAIRS = ((32, 32), (2048, 32), (32, 2048), (512, 128), (128, 512))
PREFIX_ERRORS = (-0.25, 0.0, 0.25)
POLICIES = ("A", "B", "E", "F", "G")


def simulate_policy(policy, context, growth, config, outputs, prefix_error=0.0):
    last_prompt = {STEP: 0, FLASH: 0}
    seen = {}
    state = LookaheadState(config) if policy == "G" else None
    previous = None
    total = 0.0
    models = []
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
        total += price(model, prompt, expected_cached, outputs[model])
        models.append(model)
        estimated_observation = max(0, round(prompt * (1 + prefix_error)))
        last_prompt[model] = prompt
        if policy == "F":
            seen[model] = estimated_observation
        elif policy == "G":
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
                            results = {
                                policy: simulate_policy(policy, context, growth, config, outputs, prefix_error)
                                for policy in POLICIES
                            }
                            for policy, result in results.items():
                                rows.append({
                                    "context_tokens": context,
                                    "growth_tokens": growth,
                                    "return_probability": return_probability,
                                    "cache_retention_probability": retention,
                                    "step_output_tokens": step_output,
                                    "flash_output_tokens": flash_output,
                                    "prefix_estimate_error": prefix_error,
                                    "policy": policy,
                                    "total_cost": result["total_cost"],
                                    "switches": result["switches"],
                                    "models": "".join("S" if model == STEP else "F" for model in result["models"]),
                                })
                            f_models = results["F"]["models"]
                            g_models = results["G"]["models"]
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
                                "g_conservative": conservative,
                                "f_models": "".join("S" if model == STEP else "F" for model in f_models),
                                "g_models": "".join("S" if model == STEP else "F" for model in g_models),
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
    }


def replay_run(path):
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    observed = []
    counterfactual = []
    for row in records:
        if row.get("mock") or row.get("observed") is False:
            continue
        components = cost_components(row["model"], row["prompt_tokens"], row["cached_tokens"], row["completion_tokens"])
        observed.append({"data_kind": "historical_observed", "group": row["group"], "turn": row["turn"], "model": row["model"], **components})
        if row["turn"] == 3:
            cf = cost_components(row["model"], row["prompt_tokens"], row["cached_tokens"], 32)
            counterfactual.append({"data_kind": "historical_counterfactual_output_32", "group": row["group"], "turn": row["turn"], "model": row["model"], **cf})
    replay = []
    for group in dict.fromkeys(row["group"] for row in records):
        seen = {}
        state = LookaheadState(LookaheadConfig())
        previous = None
        for row in [item for item in records if item["group"] == group]:
            prompt_estimate = row["estimated_input_tokens"]
            index = row["turn"] - 1
            f_decision = choose("F", index, prompt_estimate, seen)
            g_decision, g_details = state.decide(TRACE[index][0], prompt_estimate, previous)
            for policy in ("F", "G"):
                if policy == "F":
                    decision = f_decision
                    expected_cached = min(prompt_estimate, seen.get(decision.model, 0))
                else:
                    decision = g_decision
                    expected_cached = g_details["expected_cached_tokens"][decision.model]
                key = "step5" if decision.model == STEP else "step37-flash"
                if key == row["model_key"] and row["prompt_tokens"] is not None:
                    source = "observed"
                else:
                    source = "estimated"
                replay.append({
                    "data_kind": "historical_policy_replay_estimate",
                    "group": group,
                    "turn": row["turn"],
                    "policy": policy,
                    "actual_model": row["model_key"],
                    "replay_model": "step5" if decision.model == STEP else "step37-flash",
                    "prompt_estimate": prompt_estimate,
                    "expected_cached_estimate": expected_cached,
                    "estimated_cost_32_output": price(decision.model, prompt_estimate, expected_cached, 32),
                    "state_update_source": source,
                })
            for policy, decision in (("F", f_decision), ("G", g_decision)):
                key = "step5" if decision.model == STEP else "step37-flash"
                if key == row["model_key"] and row["prompt_tokens"] is not None:
                    observed_prompt = row["prompt_tokens"]
                    source = "observed"
                else:
                    observed_prompt = prompt_estimate
                if policy == "F":
                    seen[decision.model] = observed_prompt
                else:
                    state.observe(decision.model, observed_prompt)
            previous = g_decision.model
    return observed, counterfactual, replay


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
    replay = subparsers.add_parser("replay")
    replay.add_argument("run", type=Path)
    replay.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.command == "grid":
        rows, comparisons = run_grid()
        summary = summarize_grid(comparisons)
        if args.out:
            write_csv(args.out, rows)
        print(json.dumps(summary, indent=2))
        return 0
    observed, counterfactual, replay_rows = replay_run(args.run)
    if args.out:
        write_csv(args.out, observed + counterfactual + replay_rows)
    print(json.dumps({
        "data_kind": "mixed_historical_observed_and_counterfactual",
        "observed": observed,
        "counterfactual_output_32": counterfactual,
        "policy_replay": replay_rows,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
