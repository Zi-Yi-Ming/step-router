# Cache-aware routing with one-step lookahead

## Motivation

The existing F policy minimizes the estimated cost of the current turn. It uses the previous same-model `prompt_tokens` as the reusable-prefix estimate and a fixed expected output length. That myopic objective can ignore a future cost: switching away from a warm model may force the next turn to reprocess context that the model would otherwise have retained.

Phase 2B run `20261224T182123Z-96bf13` provides a controlled observation:

- C trajectory: Step 5, Step 5, Flash, Step 5.
- A trajectory: Step 5, Step 5, Step 5, Step 5.
- C4 reused 9,216 cached tokens after switching back.
- A4 reused 10,240 cached tokens.
- The 1,024-token difference matches the inserted tool-output size, but a single run does not identify the provider-side cache-key or eviction mechanism.

G is a research policy supported by the experiment engine through explicit A–G group selection in offline and live modes, for testing whether a one-step future-cache penalty changes decisions in useful ways. It is not part of the native gateway data path, is not a learned router, and does not claim measured savings.

## F-policy audit

F uses only information available before the current request:

- the preset complexity label for the current turn;
- the pre-routing `estimated_input_tokens`;
- the previous observed `prompt_tokens` for each logical model;
- a fixed expected output of 32 tokens.

After a successful request, the production engine updates the selected model's prefix state with the observed `prompt_tokens`. The current request's usage, actual output length, and later cache hits never affect its own decision.

Limitations:

1. A previous prompt is treated as fully reusable; there is no retention probability.
2. Context growth since the model was last used is not priced as a future cache loss.
3. There is no return probability for switching back.
4. Expected output length is not model-specific.
5. There is no minimum switch-savings threshold.

## G state

For each logical model, G maintains:

| State | Meaning |
| --- | --- |
| `last_prompt_tokens` | Last observed prompt length for that model |
| `estimated_reusable_prefix` | Previous prompt bounded by the current estimated input |
| `context_growth_since_last_use` | `max(0, current_prompt - last_prompt_tokens)` |
| `expected_output_tokens` | Configured model-specific output estimate |
| `cache_retention_probability` | Assumed probability that the previous prefix remains reusable |

Missing usage does not invent an observed prefix. The previous observed state is retained, or the expected cache remains zero if no observation exists.

## Formula

For candidate model `m`:

```text
expected_cached[m] =
    cache_retention_probability[m] * estimated_reusable_prefix[m]

immediate_cost[m] =
    price(m, current_prompt, expected_cached[m], expected_output_tokens[m])
```

For a non-cold-start decision, let `stay` be the previous model and `switch` be the other model:

```text
immediate_savings = immediate_cost[stay] - immediate_cost[switch]

expected_additional_uncached_tokens =
    cache_retention_probability[stay] * context_growth_since_last_use[stay]

future_cache_penalty =
    expected_additional_uncached_tokens
    * (uncached_input_price[stay] - cached_input_price[stay])

net_savings =
    immediate_savings
    - lookahead_weight * return_probability * future_cache_penalty
```

G switches only when `net_savings > 0` and `net_savings >= minimum_switch_savings`. Costs use the repository's CNY-per-million-token rate table. `minimum_switch_savings` is therefore measured in CNY per turn.

The capability floor is unchanged: complexity `>= 0.7` always selects Step 5. G cannot downgrade a high-difficulty task to Flash for cost reasons.

## Configuration and assumptions

`LookaheadConfig` exposes:

| Parameter | Default | Status |
| --- | ---: | --- |
| `return_probability` | 0.5 | Assumption; not calibrated from Phase 2B |
| `cache_retention_probability` | 0.9 | Assumption; not a measured provider guarantee |
| `lookahead_weight` | 1.0 | Research weight |
| `expected_output_tokens_by_model` | 32 / 32 | Assumption; configurable per model |
| `minimum_switch_savings` | 0.0 | Research threshold in CNY |

These values are hypotheses. They must not be presented as measured Step Plan parameters.

All probability and floating-point parameters are checked with `math.isfinite`. NaN, Infinity, negative weights, and negative savings thresholds are rejected before a run; JSON output is emitted with `allow_nan=False`.

## Historical replay

The replay script keeps provenance explicit:

- `successful_observed`: successful provider usage repriced with the current public rate table; eligible for policy metrics.
- `failed_observed`: failed provider request; actual consumption may be retained when usage exists, but it is not eligible for successful policy metrics.
- `mock`: local fixture data; never labeled as provider observation.
- `counterfactual_estimate`: either the third-turn output-32 estimate or an F/G policy replay.
- `simulated`: pure grid data, never pooled with historical observations.

State updates follow the production order:

1. Decide using the current pre-decision estimate and prior state.
2. If the replayed model matches the historical actual model and the request has usable successful usage, update that model's prefix state with the real `prompt_tokens`. Mock fixtures are marked `mock`; failed or missing usage leaves the previous valid prefix state untouched rather than replacing it with an estimate.
3. If the policy diverges, do not use another model's actual usage as counterfactual evidence. Fixed-history replay adds only the recorded independent input increment. If `history_mode` is missing or invalid, replay does not assume fixed history and becomes `unavailable` after divergence; model-generated history is also unavailable because the alternate assistant text cannot be reconstructed.
4. F and G keep independent divergence flags and prompt estimates. State is isolated by `run_id`, `group`, and `repeat`. Every row in a sequence must contain the same nonempty string `prefix_id`; a missing, invalid, or mismatched value makes the whole sequence unavailable.
5. G replay loads `lookahead` from the run's `run.json`, so saved model-specific output expectations, retention, return probability, lookahead weight, and switch threshold are preserved. Metadata is applied only when its `run_id` matches the sequence. Legacy metadata without `run_id` is accepted only when the input contains one distinct run ID; otherwise each sequence uses unknown history mode and the documented default G configuration. `lookahead_config_source` marks whether the G configuration was `recorded` or `default`.

Replay rows separate `estimated_policy_cost` (F's 32-token expectation or G's saved model-specific expectation) from `estimated_cost_32_output`, the fixed 32-token control cost. `policy_expected_output_tokens` and `fixed_control_output_tokens` make the two bases explicit. A computable third-turn fixed-32 counterfactual has `cost_status=estimated`; missing or invalid usage remains `unavailable`.

Regression tests run the production F and G engines and the historical replay on the same generated trajectories, including missing usage and a saved non-default G configuration. They require identical model decisions and expected cached-prefix estimates.

For Phase 2B after this correction:

- F on C: `S,S,F,S`, matching the real C trajectory.
- F on A: `S,S,F,S`, diverging only at A3.
- G on C and A: `S,F,F,S` under the default assumptions.

The A-group F replay diverges at A3. A4 therefore uses the fixed-history independent increment rather than the original A3 usage-derived estimate.

These are counterfactual policy replays, not measured G runs.

## Offline grid

`scripts/compare_lookahead.py grid` compares A, B, E, F, G, and G0 over:

- context: 2K, 8K, 16K, 32K, 64K;
- per-turn growth: 0, 256, 1,024, 4,096, 8,192;
- return probability: 0, 0.25, 0.5, 0.75, 1;
- cache retention probability: 0, 0.5, 0.9, 1;
- expected output pairs: 32/32, 2,048/32, 32/2,048, 512/128, 128/512;
- prefix-estimate error: -25%, 0, +25%.

The grid contains 7,500 simulated scenarios. It is labeled `data_kind=simulated` and is never pooled with historical observations.

G0 is an ablation control with exactly the G configuration except `lookahead_weight=0`. It isolates the value of the future-cache penalty from the other G changes.

Selected simulated findings:

- G was cheaper than F in 2,668 scenarios, equal in 4,717, and more expensive in 115.
- G was cheaper than G0 in 316 scenarios, equal in 7,046, and more expensive in 138.
- G was more conservative than F in 626 scenarios, where F chose Flash on a low-complexity turn and G stayed on Step 5.
- Higher return probability increased conservative decisions: 39 at return probability 0 versus 275 at 1.
- Higher retention increased conservatism: 15 scenarios at retention 0 versus 385 at retention 1.
- Larger context growth reduced the frequency of G being cheaper and increased conservative cases.
- Prefix underestimation (-25%) made G markedly more conservative; overestimation (+25%) made it more aggressive.
- When Step 5's expected output was much larger than Flash's, G switched more often. When Flash's expected output was much larger, G stayed on Step 5 more often.

The G0 ablation shows where the future penalty helps or hurts:

- At return probability 0 or retention probability 0, G and G0 are identical, as expected.
- With 8,192 tokens of growth, G beat G0 in 99 scenarios, lost in 38, and was conservative in 137; mean cost delta was -0.000827 CNY.
- At return probability 1, G beat G0 in 137 scenarios but lost in 112, with 249 conservative cases and a positive mean delta of +0.000466 CNY.
- At retention 0.9, G beat G0 in 68 scenarios but lost in 88; the penalty was too aggressive on average in that slice.
- With predicted outputs 32/2,048, G beat G0 in 136 scenarios and lost in 20, the strongest favorable output-asymmetry slice.
- With predicted outputs 2,048/32, G never beat G0 and lost in 9, showing over-conservatism when Step 5 output is already expensive.

These are simulated sensitivities, not measured savings.

## Output-prediction bias sensitivity

The baseline grid uses ideal output predictions: predicted and simulated actual output lengths are equal. `output-bias` decouples them while keeping the policy's predicted outputs fixed:

```bash
python scripts/compare_lookahead.py output-bias --out results/lookahead-output-bias.csv
```

Biases from -50% to +100% are applied to simulated actual output tokens. Across 7,500 scenarios per bias, G vs F remained in 2,626–2,672 cheaper, 4,717 equal, and 111–157 more-expensive cases. G vs G0 remained in 309–320 cheaper, 7,046 equal, and 134–145 more-expensive cases. The broad pattern is stable, but the realized cost delta changes with output prediction error. Because policy predictions remain fixed within each scenario, routing decisions and switch thresholds do not change.

## Reproduction

```bash
python scripts/compare_lookahead.py grid --out results/lookahead-grid.csv
python scripts/compare_lookahead.py output-bias --out results/lookahead-output-bias.csv
python scripts/compare_lookahead.py replay results/cache-20261224T182123Z-96bf13/turns.jsonl --out results/lookahead-replay.csv
python -m step_router cache --dry-run --groups G --context-tokens 8192
python -m step_router cache --mock --groups G --context-tokens 8192 --history-mode fixed --tool-output-turns 3 --task-mode information-extraction --stream
```

`results/` is ignored. No real request is required for any command above.

## Limitations

- One-step lookahead only; no multi-turn planning or learned value function.
- Return and retention probabilities are uncalibrated assumptions.
- Expected output lengths are exogenous and may be wrong.
- The output-bias grid applies a common multiplicative bias to both models; it does not cover every model-specific error pattern.
- The public price snapshot is not Step Plan subscription accounting.
- The grid is simulated and does not establish provider cache behavior.
- Phase 2B has no counterfactual real observation for the alternate model choice.
- Cache fields are provider-specific and may be absent.
- The complexity floor is a coarse capability constraint, not a quality evaluation.
