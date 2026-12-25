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
| G | Complexity + prefix-cost estimate + one-step cache lookahead | Forward-looking cache-aware prototype |

E, F, and G use the same preset complexity labels. F estimates reusable prefix length from the previous prompt seen by each model. G adds configurable retention, return probability, model-specific output estimates, and a future cache penalty. Estimates never replace observed cache fields. See [lookahead.md](lookahead.md) for the formula, assumptions, and offline comparison.

The provider model ID check is based on the logical models in the complete request plan. A or B alone may use the same provider ID for both configured models; any plan containing both logical models, including `A,B`, `B,A`, C, D, E, F, or G, rejects identical provider IDs before transport is called.

## Context and history

- Default first round: approximately 8K tokens.
- Supported targets: 8K, 16K, 32K, 64K.
- Context is built from fixed code, design notes, and simulated tool output.
- Each group/repeat gets a deterministic independent `prefix_id`.
- The system prompt is fixed and contains no timestamp.
- History is append-only: prior messages are not rewritten.
- Tool definitions, message order, and JSON serialization are stable.
- `--history-mode model` appends the previous real answer, preserving the original default.
- `--history-mode fixed` appends deterministic assistant messages for controlled comparisons.
- `--tool-output-turns 3` inserts a deterministic simulated tool result at turn 3; later turns retain it.
- `--task-mode information-extraction` uses simple extraction prompts instead of the default reasoning prompts.
- Requests are serial.
- Output is capped at 64 tokens by default for cache runs.

`--groups` selects a comma-separated subset such as `A,C`; each item must be one single group name from A–G. Empty items and multi-character substrings such as `AB` are rejected before any request. The default remains A–D, or A–F with `--policies`; G is explicit-only.

`--reasoning-effort` is forwarded only when supplied and is otherwise omitted from the request payload. Step 5 accepts `low`, `medium`, `high`, `xhigh`, and `max`; Step 3.7 Flash accepts `low`, `medium`, and `high`. A mixed-model plan accepts only the intersection of the selected models' supported values. See the [Chat Completions API reference](https://platform.stepfun.com/docs/zh/api-reference/chat/chat-completion-create).

For replay and input audits, each request record includes `prefix_id`, `history_message_count`, `prompt_sha256`, `previous_model`, and `interval_since_previous_ms`. The prompt hash covers the full serialized message list, including the fixed system message.

### F-group input and cache estimates

Before an F-group routing decision, the engine estimates the current input length independently of the current request's usage. The first turn uses a lightweight character-based estimate. Later turns start from the previous request's observed `prompt_tokens` and add an estimate for only the newly appended assistant and user messages. If the previous usage is missing, the full input falls back to a character-based estimate, while `estimated_input_delta_tokens` still counts only messages appended since the previous request. This includes newly inserted tool output without recounting tool output already present in history.

The reusable-prefix estimate remains separate: it uses the previous observed prompt length for the same logical model, bounded by the estimated current input length. F-group records persist `estimated_input_tokens`, `estimated_input_delta_tokens`, `input_estimate_method`, `estimated_cached_tokens`, and `cache_estimate_method`. The current request's real usage is never used to make its own routing decision.

### G-group lookahead

G uses the same pre-routing input estimate as F. For each model it keeps the last observed prompt, bounded reusable prefix, context growth since last use, expected output tokens, and cache retention probability. It compares the immediate stay/switch costs and subtracts a weighted, return-probability-adjusted future cache penalty. High-complexity turns still force Step 5. G records the full decision breakdown in the `lookahead` field and its effective configuration in dry-run output and `run.json`.

## Metrics

| Metric | Definition |
| --- | --- |
| `prompt_tokens` | Provider-reported input tokens |
| `cached_tokens` | Provider-reported cached input tokens, if present |
| `uncached_tokens` | `prompt_tokens - cached_tokens`, only when both are observed |
| `completion_tokens` | Provider-reported output tokens |
| `reasoning_tokens` | Provider-reported reasoning tokens, if present |
| `first_delta_ms` | First non-empty reasoning or content delta |
| `first_reasoning_ms` | First non-empty reasoning delta |
| `first_content_ms` | First non-empty content delta |
| `ttft_ms` | First content delta for streaming requests |
| `time_to_headers_ms` | Time from request start until response headers arrive |
| `sse_first_data_ms` | Arrival time of the first SSE `data:` event |
| `sse_last_data_ms` | Arrival time of the last consumed SSE `data:` event |
| `sse_data_span_ms` | Time between the first and last consumed SSE `data:` events |
| `total_latency_ms` | Complete response duration |
| `model_switch_count` | Cumulative verified switches within a group/repeat |
| `cache_hit_rate` | `sum(cached_tokens) / sum(prompt_tokens)` |
| `planned` | Requests scheduled by the run |
| `attempted` | Requests sent, including failures |
| `successful` | HTTP/content/identity-verified requests |
| `failed` | Attempted requests that did not pass validation |
| `completed` | True only when planned = attempted = successful |

Missing values are `null`. A missing cache field makes cache hit rate unobservable; it is not converted to zero.

Per-request records separate four independent checks: `transport_success` requires HTTP 200 without a transport or SSE error; `identity_verified` requires the requested, selected, and returned model identities to match; `generation_complete` requires `[DONE]` where applicable, `finish_reason=stop`, and non-empty content; `cache_observable` requires integer `prompt_tokens` and `cached_tokens`. A request is successful only when the first three checks pass. Cache observability is reported separately and does not turn an unknown cache value into zero.

Per-model cache statistics use successful, cache-observable calls and are published only for completed runs:

| Field | Definition |
| --- | --- |
| `nonzero_hit_probability` | Calls with `cached_tokens > 0` / cache-observable calls |
| `conditional_cached_tokens_sum` | Sum of cached tokens over non-zero-hit calls only |
| `conditional_cached_tokens_mean` | Mean cached tokens over non-zero-hit calls only |
| `conditional_hit_rate` | Cached tokens / prompt tokens over non-zero-hit calls only |
| `unconditional_weighted_hit_rate` | Cached tokens / prompt tokens over all cache-observable calls, including misses |

When a prefix-alignment approximation is needed, compare `cached_tokens` with the previous same-model `prompt_tokens`, not with the current prompt or a fixed alignment constant. Report conditional and unconditional results separately. Flash must be analyzed separately from Step 5.

Failed or incomplete groups retain their raw request records but do not publish aggregate token/cache/latency metrics. JSON, CSV, Markdown, and HTML all report planned/attempted/successful/failed counts and the run status. Mock, real, pending, and completed states are explicit.

SSE `error` events are failures even when partial content and `[DONE]` were received. Dual-model runs reject identical provider model IDs before any request. HTML tracks use logical model identity while retaining the actual provider ID in labels and details.

All timing fields are client-side observations. They can identify buffering, delayed headers, and gaps between SSE events, but they do not reveal server-side reasoning duration. In particular, a late first reasoning delta does not mean the server began reasoning at that timestamp.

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

The dry-run result and `run.json` record the effective non-sensitive configuration: target, selected groups, history mode, task mode, tool-output turns and size, reasoning effort, streaming, maximum output tokens, and temperature. API keys are never recorded.

## Reproducibility

```bash
python -m step_router cache --dry-run --context-tokens 8192 --repeats 1
python -m step_router cache --mock --context-tokens 8192 --repeats 1
python -m step_router cache --target direct --context-tokens 8192 --repeats 1 --stream
```

Use an explicit `--run-id` when comparing runs. Independent prefix IDs prevent accidental cross-group cache sharing and make the input trace inspectable.

Controlled offline examples:

```bash
python -m step_router cache --dry-run --groups A,C --history-mode fixed --tool-output-turns 3 --task-mode information-extraction
python -m step_router cache --mock --groups A,C --history-mode fixed --tool-output-turns 3 --task-mode information-extraction --stream
python -m step_router cache --dry-run --groups G --context-tokens 8192
python -m step_router cache --mock --groups G --context-tokens 8192 --history-mode fixed --tool-output-turns 3 --task-mode information-extraction --stream
```

The dry run prints the request plan without contacting a provider. The mock run validates instrumentation only. A live run requires an explicit quota decision and the normal `--target` configuration; there is no automatic retry or endpoint fallback.

## Interpretation boundaries

- Mock data validates instrumentation only.
- Imported data is source-unverified.
- A single repeat is observational, not statistical evidence.
- Cache fields are provider-specific.
- The experiment does not measure task quality or agent success.
- Router usage passthrough is checked separately with `python -m step_router verify`.
