# Experiment protocol

## Purpose

Observe how model switching interacts with prefix-cache reuse, token usage, TTFT, and end-to-end latency in long-context multi-turn agent traces. This phase does not train a classifier, claim routing superiority, or run a large benchmark.

## Groups

| Group | Sequence | Purpose |
| --- | --- | --- |
| A | Step 5 ×4 | Continuous Step 5 baseline |
| B | Flash ×4 | Continuous Flash baseline |
| C | Step 5, Step 5, Flash, Step 5 | Switch out and back |
| D | Step 5, Flash, Step 5, Flash | Alternating switches |
| E | Preset complexity per turn | Heuristic routing prototype |
| F | Complexity + prefix-cost estimate | Cache-aware cost prototype |

E and F use the same preset complexity labels. F estimates reusable prefix length from the previous prompt seen by each model. Estimates never replace observed cache fields.

## Context and history

- Default first round: approximately 8K tokens.
- Supported targets: 8K, 16K, 32K, 64K.
- Context is built from fixed code, design notes, and simulated tool output.
- Each group/repeat gets a deterministic independent `prefix_id`.
- The system prompt is fixed and contains no timestamp.
- History is append-only: prior messages are not rewritten.
- Tool definitions, message order, and JSON serialization are stable.
- Requests are serial.
- Output is capped at 64 tokens by default for cache runs.

## Metrics

| Metric | Definition |
| --- | --- |
| `prompt_tokens` | Provider-reported input tokens |
| `cached_tokens` | Provider-reported cached input tokens, if present |
| `uncached_tokens` | `prompt_tokens - cached_tokens`, only when both are observed |
| `completion_tokens` | Provider-reported output tokens |
| `reasoning_tokens` | Provider-reported reasoning tokens, if present |
| `first_reasoning_ms` | First non-empty reasoning delta |
| `first_content_ms` | First non-empty content delta |
| `ttft_ms` | First content delta for streaming requests |
| `total_latency_ms` | Complete response duration |
| `model_switch_count` | Cumulative verified switches within a group/repeat |
| `cache_hit_rate` | `sum(cached_tokens) / sum(prompt_tokens)` |
| `planned` | Requests scheduled by the run |
| `attempted` | Requests sent, including failures |
| `successful` | HTTP/content/identity-verified requests |
| `failed` | Attempted requests that did not pass validation |
| `completed` | True only when planned = attempted = successful |

Missing values are `null`. A missing cache field makes cache hit rate unobservable; it is not converted to zero.

Failed or incomplete groups retain their raw request records but do not publish aggregate token/cache/latency metrics. JSON, CSV, Markdown, and HTML all report planned/attempted/successful/failed counts and the run status. Mock, real, pending, and completed states are explicit.

SSE `error` events are failures even when partial content and `[DONE]` were received. Dual-model runs reject identical provider model IDs before any request. HTML tracks use logical model identity while retaining the actual provider ID in labels and details.

## Outputs

Each run creates:

```text
results/cache-<run-id>/
├── run.json
├── turns.jsonl
├── summary.csv
├── report.md
└── report.html
```

`turns.jsonl` contains one canonical record per request. `summary.csv` contains overall and per-group aggregates, including TTFT and latency P50/P95. The HTML report is interactive and contains no response text or credentials.

## Reproducibility

```bash
python -m step_router cache --dry-run --context-tokens 8192 --repeats 1
python -m step_router cache --mock --context-tokens 8192 --repeats 1
python -m step_router cache --target direct --context-tokens 8192 --repeats 1 --stream
```

Use an explicit `--run-id` when comparing runs. Independent prefix IDs prevent accidental cross-group cache sharing and make the input trace inspectable.

## Interpretation boundaries

- Mock data validates instrumentation only.
- Imported data is source-unverified.
- A single repeat is observational, not statistical evidence.
- Cache fields are provider-specific.
- The experiment does not measure task quality or agent success.
- Router usage passthrough is checked separately with `python -m step_router verify`.
