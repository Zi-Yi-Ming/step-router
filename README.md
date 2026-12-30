# Step Router

English · [简体中文](README.zh-CN.md) · [Runtime](docs/runtime.md) · [Native routing](docs/native-routing.md)

Lightweight Step Plan routing for Coding Agents and everyday development, powered by official vLLM Semantic Router.

Step Router exposes either OpenAI Chat Completions (the default) or native Anthropic Messages and uses upstream vLLM Semantic Router to select between Step 5 and Step 3.7 Flash. The online path uses deterministic Keyword, Conversation, and Context rules; Python does not proxy or select models for live requests. Offline research tools remain available, but are not part of the online selection path.

This project is not an official StepFun service and is not affiliated with StepFun's hosted offerings.

## Features
- OpenAI-compatible Chat Completions endpoint on `127.0.0.1:8899`.
- Opt-in native Anthropic Messages endpoint for Step Code at `/v1/messages`.
- Automatic rule-based routing through vLLM Semantic Router v0.5.0.
- Explicit Step 5 and Step 3.7 Flash entrypoints, plus offline research tooling.

## Quick Start
Use Python 3.12. For router startup, use a running Docker Desktop or Docker Engine daemon.

```bash
git clone https://github.com/Zi-Yi-Ming/step-router.git
cd step-router
python -m pip install -r requirements.txt
```

The offline demo uses only the Python standard library. PyYAML is required for router validation and startup.

| Command | Additional requirements |
| --- | --- |
| `python -m step_router demo` | None; offline |
| `python -m step_router router start` | Docker and `STEP_PLAN_API_KEY` |
| `python -m step_router router start --profile messages` | Docker and `STEP_PLAN_API_KEY` |
| `python -m step_router router status` | Docker |

Optional offline configuration validation is separate from startup:

```bash
python -m step_router router validate
```

`router validate` requires the host-side `vllm-sr` 0.5.0 CLI, found on `PATH`, in a repository-local virtual environment, or through `VLLM_SR_BIN`. It is not a prerequisite for `router start`, which uses the official Docker image directly and does not require that CLI.

Configure a Step Plan API Key in Bash:

```bash
export STEP_PLAN_API_KEY="your-step-plan-key"
```

Or create/update the ignored local `.env` file from PowerShell with hidden input:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/init_credentials.ps1
```

Process environment variables override `.env`. Never commit API keys or real request logs.

Start and inspect the router from the repository root in Bash or PowerShell:

```bash
python -m step_router router start
python -m step_router router status
```

A successful `start` means the container was created, not that the service is ready. `status` reports container state only. Check local HTTP readiness:

```bash
curl -fsS http://127.0.0.1:8899/v1/models
```

```powershell
Invoke-RestMethod http://127.0.0.1:8899/v1/models
```

The returned model list should contain `step-router`. If the container was just started, wait and retry. This check only proves that the local HTTP service and entrypoint are reachable; it does not prove that the upstream API Key is valid or that a real model request will succeed.

## Protocol profiles

`openai` is the default and preserves the existing Chat Completions behavior. `messages` opts into native Anthropic Messages on the same loopback port. One running router instance serves one profile; stop it before switching profiles.

```bash
python -m step_router router validate --profile openai
python -m step_router router validate --profile messages
python -m step_router router start --profile messages
```

`start` and `validate` use the same profile selection and rendering code. Both reject unknown profiles. `STEP_PLAN_PROTOCOL` still controls only the HTTP/HTTPS scheme, not the API format.

For Step Code, configure an Anthropic-compatible provider manually:

```text
Base URL: http://127.0.0.1:8899/v1
Model: step-router
```

Use `step-router` for automatic routing, `step-5-explicit` to pin Step 5, or `step-3.7-flash-explicit` to pin Flash. Step Code appends `/messages`; the upstream base remains `https://api.stepfun.com/step_plan/v1` so the final path is `/step_plan/v1/messages`. Step Router does not modify Step Code's global configuration.

The Messages profile retains the same entrypoints, recipes, native signals, priorities, conservative tool-loop upgrade, and explicit aliases as OpenAI. It does not add Decision Model routing, cache-aware switching, Hold policies, or a Python inference proxy. OpenAI and Messages clients cannot use different native backend profiles on the same running instance.

## Client Configuration
```text
Base URL: http://127.0.0.1:8899/v1
Model: step-router
```

Use `step-router` for automatic routing, `step-5-explicit` to pin Step 5, or `step-3.7-flash-explicit` to pin Flash. Historical static aliases are documented in [native routing](docs/native-routing.md).

The automatic `step-router` entrypoint supports `reasoning_effort` values `low`, `medium`, and `high`. Use `step-5-explicit` for `xhigh` or `max`; the router passes the value through without clamping it.

The following request calls the configured Step Plan backend and consumes real Step Plan quota.

```bash
curl http://127.0.0.1:8899/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"step-router","messages":[{"role":"user","content":"Translate this sentence into English: 今天天气很好。"}],"stream":false}'
```

After finishing client requests, stop and remove the container:

```bash
python -m step_router router stop
```

## Routing Behavior
| Request pattern | Selected model |
| --- | --- |
| Complex coding, refactoring, code review, or multi-step planning | Step 5 |
| History-dependent continuation or an active tool loop | Step 5 |
| Narrow translation, extraction, formatting, rewriting, or summarization | Step 3.7 Flash |
| No rule matched | Step 5 |

vLLM Semantic Router performs this selection online before forwarding the request. Complex rules outrank simple rules. These are explainable deterministic rules, not a trained semantic classifier.

## Research & Evaluation
The repository also includes offline cache experiments and synthetic semantic-routing evaluations. They are research tools, not production guarantees.

- [Three-model comparison: Kai, Vela, and Pico](docs/decision-model-comparison.md) — latest evaluation report.
- [Semantic routing evaluation](docs/semantic-routing-evaluation.md).
- [Cache experiment protocol](docs/experiment.md).
- [One-step lookahead design](docs/lookahead.md).
- [Architecture](docs/architecture.md).

Kai, Vela, and Pico are experimental candidates, not the default online routing policy. Historical Native E2E latency data is marked `unverified` where applicable. The repository does not claim confirmed real-API cost savings, improved Coding Agent success rates, or confirmed cache benefits.

## Documentation
- [Runtime setup and credentials](docs/runtime.md).
- [Native routing rules, headers, and examples](docs/native-routing.md).
- [Contribution guide](CONTRIBUTING.md).

## Validation
Both `openai` and `messages` profiles pass integration tests against the official vLLM Semantic Router v0.5.0 image with a local Mock upstream.

- Messages covers dynamic routing, both explicit aliases, JSON/SSE, tool-error history, session affinity, and authentication propagation.
- OpenAI passes the existing 53 routing cases plus connectivity, tool-loop, and streaming regressions.
- The A–G cache mock is a separate in-process check and does not traverse the Router or Mock HTTP server.

Real Step Plan, real Step Code CLI, and resume stability have not been validated for this product version. Historical Phase 5D-1C results remain separate prior evidence.

## Limitations
- Independent product; not an official StepFun service.
- No cache-aware online routing or automatic reasoning-effort scheduling is implemented.
- Synthetic evaluation labels do not measure real answer quality, task success, cost savings, or cache benefits.
