# Semantic routing metrics

This document defines the canonical offline routing metrics and their compatibility mapping to legacy fields. Model names are `step-5` (Step 5) and `step-3.7-flash` (Flash).

## Common semantics

- Metrics are computed from cases paired with their prediction rows.
- `numerator` and `denominator` count successfully routed cases (`status == "ok"`); failed, missing, and unavailable predictions are not treated as zero-valued routes.
- `rate` is `numerator / denominator`, or `null` when the routed denominator is zero.
- Canonical conditional metrics also report `eligible_cases`, the number of all input cases meeting the denominator condition, and `unrouted_cases`, the eligible cases without a successful route.
- Difficulty conditions use the dataset's labeled `difficulty`, not a model-predicted difficulty.

## Canonical metrics

Canonical fields are emitted under `metrics.strategies.<strategy>.model_routing` in `metrics.json`.

| Field | Denominator | Numerator |
|---|---|---|
| `step5_preferred_to_flash_rate` | Routed cases with `preferred_model == "step-5"` | Cases selecting Flash |
| `unsafe_downgrade_rate` | Routed cases with `acceptable_models == ["step-5"]` | Cases selecting Flash |
| `over_routing_rate` | Routed cases with `acceptable_models == ["step-3.7-flash"]` | Cases selecting Step 5 |
| `easy_over_routing_rate` | Routed cases with `acceptable_models == ["step-3.7-flash"]` and `difficulty == "easy"` | Cases selecting Step 5 |

`both_acceptable_selection` reports selection among routed cases whose `acceptable_models` contains both models, regardless of list order:

```json
{
  "flash": {"numerator": 0, "denominator": 0, "rate": null},
  "step5": {"numerator": 0, "denominator": 0, "rate": null},
  "eligible_cases": 0,
  "unrouted_cases": 0
}
```

Both-acceptable cases are valid under either selection. They are excluded from the strict `unsafe_downgrade_rate` denominator. A Flash selection on a both-acceptable case whose preferred model is Step 5 still contributes to `step5_preferred_to_flash_rate`, because that metric measures preference agreement rather than strict safety.

## Legacy compatibility mapping

Legacy fields remain present and retain their existing calculations.

| Canonical field | Legacy field | Compatibility |
|---|---|---|
| `step5_preferred_to_flash_rate` | `unsafe_downgrade` | Identical semantics: Step 5 preferred, Flash selected. |
| `unsafe_downgrade_rate` | `flash_unacceptable_downgrade` | Equivalent for the validated two-model dataset; the canonical field uses the exact strict denominator `acceptable_models == ["step-5"]`. |
| `over_routing_rate` | `over_routing.flash_only_acceptable` | Identical semantics. |
| `easy_over_routing_rate` | `over_routing.flash_only_easy` | Identical semantics. |
| `both_acceptable_selection.step5` | `over_routing.two_model_acceptable` | Identical Step 5 selection rate among both-acceptable cases. |
| `both_acceptable_selection.flash` | None | New complementary Flash selection rate. |

The legacy name `unsafe_downgrade` must not be silently redefined as the strict metric. It continues to include Step 5-preferred both-acceptable cases; `unsafe_downgrade_rate` is the strict safety metric.

## Bootstrap and zero-observation handling

- `scripts/bootstrap_semantic_metrics.py` resamples families with replacement and preserves duplicate cluster multiplicity.
- All strategies and metrics use the same family resampling indices for a run, and paired intervals are computed directly from strategy differences.
- Technical inference repeats are not independent samples; the bootstrap consumes one prediction per case.
- A zero count such as R2's `0/22` strict unsafe downgrade can produce a degenerate ordinary bootstrap interval of `[0,0]`. This does not prove a true zero error rate. The bootstrap output includes a Wilson 95% reference interval (`[0, 0.1487]` for R2) under an independent-Bernoulli assumption; that assumption is only descriptive because cases are family-correlated and synthetic.

## Paired comparisons and analysis output

`comparison.csv` and the paired-comparisons section of `analysis.md` include the canonical paired metrics:

- `step5_preferred_to_flash_rate`
- `unsafe_downgrade_rate`
- `over_routing_rate`
- `easy_over_routing_rate`
- `both_acceptable_flash_rate`
- `both_acceptable_step5_rate`

Paired metrics use the intersection of case IDs with successful routes in both strategies, then apply the same metric-specific eligibility condition. Legacy paired metric names remain unchanged. The generated `analysis.md` also includes a canonical routing summary table with numerator/denominator/rate values.

## Held-out verification and recheck boundary

The version-controlled `tests/fixtures/semantic_routing/heldout_decisions.json` contains 80 sanitized held-out case records covering the observed R2/R3/R4/native decisions; fixed R0/R1 routes are derived from the same cases. The records comprise 22 Step 5-only, 33 Flash-only, and 25 both-acceptable cases. The strict counts below were reconciled against that evidence; no labels or result artifacts were changed.

| Strategy/source | Flash-only to Step 5 | Step 5-only to Flash |
|---|---:|---:|
| R2 | 26 | 0 |
| R3 | 6 | 5 |
| R4 | 10 | 4 |
| Native Semantic | 6 | 4 |

All observed counts match the expected values.

Recheck the aggregate routing metrics from the repository root with:

```bash
python scripts/recheck_semantic_evaluation.py \
  --decisions tests/fixtures/semantic_routing/heldout_decisions.json
```

This is an offline aggregate check only. It requires no model weights, Docker, real API, credentials, or original `results/` directory. It does not rerun inference or verify latency, performance, real forward passes, or per-case prompt/preprocessing equivalence; those remain outside the recheck boundary.
