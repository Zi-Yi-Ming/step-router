# Architecture

## Goals

- One HTTP/SSE client for direct Step Plan and local Router traffic.
- One cache experiment engine for A–G policies.
- One canonical metric schema across live, imported, mock, and simulated data.
- A thin operational layer around the official vLLM Semantic Router image.
- No credentials or real artifacts in Git.

## Modules

| Module | Responsibility |
| --- | --- |
| `step_router/__main__.py` | CLI dispatch and backward-compatible commands |
| `step_router/client.py` | Single HTTP/SSE client, stream parsing, direct/router adapters |
| `step_router/settings.py` | Model IDs, entrypoints, Step Plan path policy |
| `step_router/env.py` | `.env` parsing with process-environment precedence |
| `step_router/telemetry.py` | Usage extraction and validation |
| `step_router/identity.py` | Requested/selected/response model identity and upstream-path validation |
| `step_router/experiment.py` | Shared model constants, cost components, E/F policy helpers, legacy summary compatibility |
| `step_router/lookahead.py` | G-group one-step cache-aware lookahead state and decision formula |
| `step_router/cache.py` | Serial cache experiment engine and JSONL/CSV/Markdown/HTML output |
| `step_router/verify.py` | Direct vs Router connectivity and usage-passthrough checks |
| `step_router/router.py` | Config rendering, Docker lifecycle, offline validation |
| `step_router/importer.py` | Strict import of GitHub and StepThesis JSONL records |
| `step_router/report.py` | Interactive HTML report shared by demo, probe, cache, and import |

## Request flow

```text
CLI
  -> cache / verify / smoke
  -> client.request_chat
  -> direct Step Plan OR local Router
  -> telemetry.extract_usage_metrics
  -> canonical record
  -> JSONL / CSV / Markdown / HTML
```

`client.call` remains as a compatibility adapter for the original smoke/probe row format. It delegates to `request_chat`; there is no second HTTP implementation.

## Router flow

```text
config/router.yaml
  -> router.render_config
  -> write config/router.runtime.yaml.tmp
  -> validate_rendered_backends on the temporary file
  -> atomically replace config/router.runtime.yaml
  -> docker run official v0.5.0 image
  -> standalone listener 127.0.0.1:8899
  -> native-routing recipe OR preserved static recipe
  -> Step Plan /step_plan/v1/chat/completions
```

The Key is passed by environment-variable name. The runtime config contains only `api_key_env: STEP_PLAN_API_KEY`.

`render_config` writes and validates the temporary file before atomically replacing the runtime file. If validation fails, the existing runtime file is left untouched and the temporary file is removed.

`step-router` is the only online automatic model-selection entrypoint. Its native recipe evaluates Keyword, Conversation, and Context signals and selects one of the two existing logical models. Python does not inspect or rewrite live requests for this entrypoint. The original `default` and `flash-baseline` recipes remain unchanged for experiment compatibility.

The explicit aliases `step-5-explicit` and `step-3.7-flash-explicit` reuse those static recipes. Semantic Router v0.5.0 rejects an entrypoint whose name equals a configured backend model or provider model ID, so the raw provider IDs `step-5` and `step-3.7-flash` are not published as entrypoints.

Automatic `step-router` routing supports client `reasoning_effort` values `low`, `medium`, and `high`; use `step-5-explicit` for `xhigh` or `max`. The router does not clamp or rewrite the value. Auto and fixed Step 5 use adaptive thinking; fixed Flash keeps its default budget-based thinking request shape, and no automatic reasoning-effort scheduling is implemented. Native routing is mock-validated for the rule matrix; non-interactive real Step Plan validation has covered fixed Step 5/Flash, Auto → Step 5/Flash, a real Flash tool call with follow-up, same-session restore, and partial Auto tool loops/cross-model continuity (Auto T1/T2/T3). The real HTTPS upstream request body was not directly observed. Cache-aware online routing, interactive TTY sessions, and task-level quality or benefit claims remain unverified.

## Canonical cache record

Important fields:

- identity: `run_id`, `group`, `repeat`, `turn`, `model`, `model_key`, `request_model`;
- provenance: `mock`, `observed`, `data_source`;
- usage: `prompt_tokens`, `cached_tokens`, `uncached_tokens`, `completion_tokens`, `reasoning_tokens`;
- timing: `first_reasoning_ms`, `first_content_ms`, `ttft_ms`, `total_latency_ms`;
- routing: `model_switched`, `model_switch_count`;
- estimates: `predicted_cached_tokens`, `cache_estimate_source`, `lookahead` decision details;
- transport: `http_status`, `request_id`, `request_url_path`, Router headers;
- raw provider data: `usage`, `usage_metrics`.

Observed values, estimates, and mock values are separate fields. Missing observations are `null`.

Identity validation distinguishes `requested_model`, `selected_model`, and `response_model`. Direct calls require the response model to match the requested provider ID. Router calls require the expected logical selection and decision, an `upstream` response path, and a response model matching the native ID, Router alias, or selected alias. Invalid responses stop the run and never update prefix estimates or successful statistics.

## Report compatibility

The HTML reporter consumes a legacy row view generated from canonical records. The final CSV is written by the cache engine after HTML generation so it retains the unified metric names.

## Security boundaries

- `.env` is local-only and ignored.
- Process environment wins over file values.
- Direct Step Plan host/path is validated before connection.
- Redirects are not followed.
- Errors and reports redact the configured Key.
- Docker inspects/stops only the named Step Router container.
- `results/`, runtime config, upstream checkouts, models, and logs are ignored.
