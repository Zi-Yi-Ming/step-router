# Native Step routing

## What this is

`step-router` is a native vLLM Semantic Router v0.5.0 entrypoint for choosing between Step 5 and Step 3.7 Flash. It uses deterministic Keyword, Conversation, and Context rules. Semantic Router is the only online model-selection point; Python does not proxy or classify live requests.

This is an independent, lightweight baseline intended for Coding Agent traffic, not a trained semantic router and not an official StepFun service.

## Models and entrypoints

| Public model | Purpose | Backend |
| --- | --- | --- |
| `step-router` | Automatic rule-based routing | `step-5` or `step-3.7-flash` |
| `step-5-explicit` | Pin Step 5 | `step-5` |
| `step-3.7-flash-explicit` | Pin Step 3.7 Flash | `step-3.7-flash` |
| `stepthesis/step5` | Preserved research alias | `step-5` |
| `stepthesis/step37-flash` | Preserved research alias | `step-3.7-flash` |
| `step-router-v2` | Preserved fixed Step 5 baseline | `step-5` |
| `vllm-sr/auto` | Preserved fixed Step 5 baseline | `step-5` |

Semantic Router v0.5.0 rejects an entrypoint whose name equals a configured backend model or provider model ID. Therefore `step-5` and `step-3.7-flash` remain provider model IDs, while the explicit public aliases use an `-explicit` suffix.

## Routing policy

The native recipe evaluates rules in priority order:

| Priority | Decision | Trigger | Model |
| ---: | --- | --- | --- |
| 400 | `step5-complex` | Architecture, refactor, cross-file work, root cause, race/concurrency/deadlock, data consistency, code review, multi-step planning, complex reasoning | Step 5 |
| 350 | `step5-long-history` | Long context plus explicit continuation language | Step 5 |
| 320 | `step5-tool-loop` | Active tool loop | Step 5 |
| 300 | `step5-history` | Short continuation or retry language | Step 5 |
| 200 | `flash-simple` | Narrow translation, extraction, conversion, formatting, rewriting, or summarization | Flash |
| 100 | `step5-default` | No narrow simple rule matched | Step 5 |

Complex rules intentionally outrank simple rules. For example, “translate the comments and refactor the authentication module” selects Step 5.

Only the presence of `tools` does not force Step 5. An active tool loop does. This is a temporary conservative rule, not full session continuity.

The rules support common Chinese and English phrases. They do not understand arbitrary code semantics, and passing the fixture suite is not a measurement of real task-routing accuracy.

## Start

Two protocol profiles share the routing configuration:

```bash
python -m step_router router start                    # openai (default)
python -m step_router router start --profile openai
python -m step_router router start --profile messages
python -m step_router router validate --profile messages
```

`start` and `validate` use the same renderer. Stop the current instance before switching profiles. OpenAI remains the default for existing Chat Completions clients.

Use Python 3.12 and install the declared dependency:

```bash
python -m pip install -r requirements.txt
```

Optional offline configuration validation requires the vLLM Semantic Router v0.5.0 CLI (`vllm-sr` on `PATH`, in a repository-local virtual environment, or selected by `VLLM_SR_BIN`). It runs offline, does not require Docker or a real Step Plan key, and is not a prerequisite for `router start`.

```bash
python -m step_router router validate
```

`router start` requires a usable Docker daemon and `STEP_PLAN_API_KEY`. It uses the official Docker image directly and does not require the host-side `vllm-sr` CLI. See [runtime setup](runtime.md) for credential options.

```bash
export STEP_PLAN_API_KEY=...
```

Start and inspect the router:

```bash
python -m step_router router start
python -m step_router router status
```

A successful `start` means the container was created; service readiness is not checked. `status` reports container state only. Check local HTTP readiness:

```bash
curl -fsS http://127.0.0.1:8899/v1/models
```

```powershell
Invoke-RestMethod http://127.0.0.1:8899/v1/models
```

The returned model list should contain `step-router`. If the container was just started, wait and retry. This check only proves that the local HTTP service and entrypoint are reachable; it does not prove that the upstream API Key is valid or that a real model request will succeed.

The rendered configuration is parsed as safe YAML and checked before Docker starts. Every `providers.models[].backend_refs[]` entry must contain a valid endpoint matching the configured Step Plan base URL; malformed structures and duplicate YAML keys are rejected. Production mode accepts only:

```text
https://api.stepfun.com/step_plan/v1
```

The router does not fall back to the ordinary paid API or an international endpoint.

## OpenAI Chat Completions

The following request uses the configured Step Plan backend and consumes real Step Plan quota. The default loopback listener does not configure gateway authentication.

```bash
curl http://127.0.0.1:8899/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "step-router",
    "messages": [
      {"role": "user", "content": "Translate this sentence into English: 今天天气很好。"}
    ],
    "stream": false
  }'
```

For a pinned model:

```json
{
  "model": "step-5-explicit",
  "messages": [{"role": "user", "content": "Design the architecture for this service."}]
}
```

After finishing client requests, stop and remove the container:

```bash
python -m step_router router stop
```

## Anthropic Messages for Step Code

Start the opt-in Messages profile and manually point an Anthropic-compatible Step Code provider at `http://127.0.0.1:8899/v1`, using `step-router`, `step-5-explicit`, or `step-3.7-flash-explicit`. The client calls `/v1/messages`; Semantic Router forwards to `https://api.stepfun.com/step_plan/v1/messages` with `x-api-key` authentication. The `/step_plan/v1` base path is required.

Messages and OpenAI use identical entrypoints, recipes, model references, priorities, and tool-loop rules. The differences are limited to the listener API, model `api_format`, backend provider, and auth fields. There is no Python inference proxy, Decision Model, cache-aware switching, or Hold policy. Step Code's global configuration is not modified automatically.

## Inspect the selected model

Semantic Router returns public routing headers:

- `x-vsr-selected-model`: logical model, such as `step5` or `step37-flash`.
- `x-vsr-selected-decision`: matched decision, such as `flash-simple` or `step5-complex`.
- `x-vsr-response-path`: expected to be `upstream`.

Use `curl -i` or inspect headers in your client. Detailed `x-vsr-trace` output is not enabled in the production template. Enable debug headers only in a separate local test configuration.

## Reasoning effort

The native recipe does not set or rewrite `reasoning_effort`. Client values pass through to the selected backend.

Validated with the mock backend:

- no `reasoning_effort`;
- `low`;
- `medium`;
- `high`;
- explicit `step-5-explicit` with `xhigh`;
- explicit `step-5-explicit` with `max`.

Semantic Router v0.5.0 has no native request-effort signal that can prevent an automatic Flash selection from receiving `xhigh` or `max`. The automatic entrypoint is therefore documented as supporting `low`, `medium`, and `high` only. Use `step-5-explicit` for `xhigh` and `max`. The router does not silently clamp or rewrite the client value.

## Tool calling

The mock integration verifies a complete Chat Completions tool loop:

1. The client sends `tools` and `tool_choice`.
2. The mock returns `assistant.tool_calls` with `finish_reason=tool_calls`.
3. The client resends the assistant tool call and appends a `role=tool` result.
4. Semantic Router forwards the preserved call ID, arguments, tools, tool choice, roles, and order.
5. The active tool-loop continuation selects Step 5 and receives a final text answer.

A tool-call response with no text content is treated as a valid tool call. Plain-text responses retain the existing strict completion checks.

## SSE and usage

The mock integration covers:

- normal content deltas;
- `reasoning` and `reasoning_content`;
- terminal usage;
- `prompt_tokens_details.cached_tokens`;
- `completion_tokens_details.reasoning_tokens`;
- `[DONE]`;
- explicit SSE error events.

These are mock protocol checks, not evidence of real Step Plan performance or cache behavior.

## Validation

```bash
python -m unittest tests.test_native_routing tests.test_mock_step_plan -v
python -m unittest discover -s tests -v
python -m compileall -q step_router scripts tests
VLLM_SR_BIN=/path/to/vllm-sr python -m step_router router validate
python scripts/integration_mock.py
python scripts/integration_mock.py --profile messages
```

The Docker integration uses the official v0.5.0 image, a local mock Step Plan backend, a unique container name, an owner label, dynamic ports, and temporary directories. It checks both response headers and the final request received by the mock backend. Both profiles pass this integration: OpenAI covers connectivity, 53 routing cases, tool loop, and streaming regressions; Messages covers dynamic routing, both explicit aliases, JSON/SSE, tool-error history, session affinity, and authentication propagation. The OpenAI A–G cache regression is a separate Python in-process mock run (28 requests); it does not traverse the Router container or Mock HTTP server and is not real Step Plan evidence.

The Messages profile passes official-image integration with a local Mock upstream. Session-affinity preservation within the checked tool loop is not task-level Hold. The current product version also completed non-interactive real Step Plan validation through the production `sr` launcher (fixed Step 5/Flash, Auto → Step 5/Flash, real Flash read-tool call with tool-result follow-up, same-session `-c` restore, Auto preference restore, second-terminal no-key reuse, and partial Auto tool loops/cross-model continuity: Auto T1 Flash→Step 5 tool loop, Auto T2 restored-session multiple tool calls, Auto T3 restored-session cross-model selection). Auto and fixed Step 5 use adaptive thinking; fixed Flash keeps its default budget-based thinking request shape; no automatic effort scheduling is implemented. The real HTTPS upstream request body was not directly observed, and Router v0.5.0 may surface Step Plan errors as a generic HTTP 400. Historical Phase 5D-1C results remain separate prior evidence.

## Not yet validated

- interactive TTY Coding Agent sessions;
- long-running stability and complex real engineering tasks;
- arbitrary tool coverage or arbitrary cross-model history continuity beyond the checked Auto T1/T2/T3 cases;
- routing quality or task success across a task suite;
- cache-aware online routing;
- automatic reasoning-effort scheduling;
- automatic `xhigh` / `max` safety on Flash;
- compaction continuity and full session affinity.

## Future work

Future work may evaluate a newer pinned Semantic Router version for native effort policies, effort ladders, warm-model tracking, tool-turn decision hold, and compaction continuity. Any upgrade must be opt-in and must preserve the current v0.5.0 experiment entrypoints.
