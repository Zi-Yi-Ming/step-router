# Step Router

English · [简体中文](README.zh-CN.md) · [Runtime](docs/runtime.md) · [Experiment protocol](docs/experiment.md) · [Lookahead](docs/lookahead.md) · [Contributing](CONTRIBUTING.md)

**When should a coding agent switch models if its current model already has a warm prompt cache?**

Step Router is a research prototype for comparing Step 5 and Step 3.7 Flash on multi-turn workloads. Replay the same task sequence, inspect which model each policy selects, and compare prefix reuse, latency and estimated cost. Run locally, call Step Plan directly, or route through [vLLM Semantic Router](https://github.com/vllm-project/semantic-router).

This project is independent of StepFun’s hosted service. The A–G experiment policies use preset difficulty scores and prefix estimates; native `step-router` instead uses deterministic routing rules. Live Coding Agent task quality and production benefits remain unverified.

## Native dynamic routing

Step Router now exposes a native `step-router` entrypoint backed by vLLM Semantic Router v0.5.0. Semantic Router evaluates deterministic Keyword, Conversation, and Context rules and selects `step-5` or `step-3.7-flash` before forwarding the request. Python does not select a model in the online path.

Prerequisites: Python 3.12, PyYAML (`python -m pip install -r requirements.txt`), the vLLM Semantic Router v0.5.0 CLI (`vllm-sr` on `PATH`, in a repository-local virtual environment, or selected by `VLLM_SR_BIN`), and a usable Docker daemon. See [runtime setup](docs/runtime.md) before continuing.

```bash
export STEP_PLAN_API_KEY=...
python -m step_router router validate
python -m step_router router start
```

Configure any OpenAI-compatible client with:

```text
Base URL: http://localhost:8899/v1
Model: step-router
```

Use `step-5-explicit` or `step-3.7-flash-explicit` when the client must pin a model. The raw names `step-5` and `step-3.7-flash` remain provider model IDs because Semantic Router v0.5.0 rejects entrypoint names that collide with configured backend model IDs.

The automatic `step-router` entrypoint supports client `reasoning_effort` values `low`, `medium`, and `high` only. Use `step-5-explicit` for `xhigh` or `max`; the router passes the value through and does not automatically clamp or rewrite it.

The baseline sends requests matching narrow translation, extraction, formatting, rewriting, and summarization rules to Flash. Requests matching complex-coding, review, planning, continuation, and active-tool-loop rules use Step 5. Unmatched requests default to Step 5. These are explainable routing rules, not a trained semantic classifier.

Native routing has been checked with mock protocol and integration tests only. Real Step Plan responses, real Coding Agent sessions, cache-aware online routing, and automatic reasoning-effort scheduling remain unverified.

See [native routing](docs/native-routing.md) for rules, request examples, response headers, validation, and current limitations.

## Semantic Routing Evaluation

Phase 4C-1 evaluated Kai 0.6B on 120 synthetic Coding Agent requests split into 40 development and 80 held-out test cases. The native experiment used vLLM Semantic Router v0.5.0 with a `model_runtime` deployment attached to an external `vllm-srun 0.2.0` runtime, Kai CPU FP32, and a local Mock Step Plan backend; it made no real API calls.

Kai reduced easy Flash-only over-routing from 19/26 under the current rules to 3/26, but strict Step 5-only downgrades rose from 0/22 to 5/22 for offline R3 and 4/22 for native semantic routing. The semantic path added a paired end-to-end P50 of 348.7 ms and P95 of 449.1 ms on CPU, with a 31.7 s cold start and about 4.0 GiB peak working set. These synthetic results do not establish real Coding Agent success gains or API cost savings, and production routing remains unchanged.

The experiment uses [config/semantic-routing-evaluation.yaml](config/semantic-routing-evaluation.yaml), not the production [config/router.yaml](config/router.yaml). See the [Semantic Routing Evaluation report](docs/semantic-routing-evaluation.md) for both the overall 80-case and automatic-only 76-case comparisons, attribution, limitations, and reproduction boundaries.

## Run the demo

Use Python 3.12 from the repository root. The offline demo needs only the standard library.

```bash
python -m step_router demo
```

Open the printed `results/demo-*/report.html` locally. The six traces show simulated cache reuse. Move the sliders to change the reusable prefix and expected output length. The demo makes no API calls.

## Try one routing decision

Suppose Step 5 has already processed 30,000 of the next 31,000 input tokens. Flash has a cold cache. The next task is simple enough for either model.

```bash
python -m step_router decide --complexity 0.2 --prompt 31000 --step-cached 30000 --output 32
```

| Expected output | Step 5 | Step 3.7 Flash | Selected |
| ---: | ---: | ---: | --- |
| 32 tokens | ¥0.02864 | ¥0.04211 | Step 5 |
| 2,048 tokens | ¥0.06896 | ¥0.05844 | Step 3.7 Flash |

These estimates use the [price snapshot](step_router/experiment.py) and assume equal output lengths. The [public tariff](https://platform.stepfun.com/docs/zh/guides/pricing/details) and Step Plan subscription accounting are separate. Replace `32` with `2048` to reproduce the second row.

## Compare policies

The A–G groups below belong to the experiment runner: E uses preset per-turn difficulty, F adds prefix-cost estimates, and G adds one-step cache lookahead. They are separate from native `step-router`, which uses deterministic Keyword, Conversation, and Context rules with no Python-side online model selection.

| Group | Policy | Four turns |
| --- | --- | --- |
| A | Step 5 baseline | S S S S |
| B | Flash baseline | F F F F |
| C | Switch out and back | S S F S |
| D | Alternate | S F S F |
| E | Route by preset difficulty | S F F S |
| F | Route by difficulty and estimated prefix reuse | Selected per turn |
| G | Route by difficulty, prefix reuse, and one-step cache lookahead | Selected per turn |

Compare the last turn of C with the last turn of A to investigate cache reuse after switching back. Compare E with F to isolate the effect of adding prefix estimates. The weighted hit rate is total cached tokens divided by total prompt tokens. Missing cache telemetry remains unknown.

## Controlled replay

Select only the groups you need, keep assistant history fixed, and insert a deterministic tool result at chosen turns:

```bash
python -m step_router cache --dry-run --groups A,C --history-mode fixed --tool-output-turns 3 --task-mode information-extraction
python -m step_router cache --mock --groups A,C --history-mode fixed --tool-output-turns 3 --task-mode information-extraction --stream
```

Both commands are offline. The defaults remain A–D, model-generated history, reasoning tasks, and no `reasoning_effort`. Live runs are serial, stop on the first failure, and never retry or fall back to another endpoint.

Group names must be individual letters A–G. Dual-model plans reject identical provider model IDs before transport, while single-model A or B runs remain allowed. F-group routing estimates newly appended input, including tool output, before selecting a model and records the estimate separately from observed usage. G adds a configurable one-step future-cache penalty; it is enabled only by explicit `--groups G` and preserves the Step 5 capability floor.

## Plan a run

```bash
python -m step_router smoke --target direct
python -m step_router probe --target direct --size-k 8
python -m step_router probe --target router --size-k 8 --policies
python -m step_router report path/to/cache-experiment.jsonl
```

- `smoke` and `probe` print a plan by default. Adding `--live` sends requests and may consume quota. The default probe schedules 16 calls. Adding `--policies` schedules 24.
- Direct mode uses the Step Plan endpoint and `STEP_PLAN_API_KEY`. Keep secrets in environment variables or a local, ignored `.env` file. See [the example](.env.example).
- Router mode expects a local gateway on port 8899 with static aliases `stepthesis/step5` and `stepthesis/step37-flash`. Verify its upstream configuration before sending requests.
- `report` reads completed A–D traces locally. Use one JSONL row per turn, grouped in sequences of four. It never contacts a provider.

## Local gateway

Run the Python-only mock pipeline with `python -m step_router cache --mock --context-tokens 8192`. It defaults to A–D (16 requests at one repeat); use `--groups A,B,C,D,E,F,G` for all seven groups (28 requests). The optional Docker setup uses vLLM Semantic Router v0.5.0. `step-router` is the new native dynamic entrypoint. The original aliases remain static and `step-router-v2` still selects Step 5. The separate experiment engine still selects models in live or mock E/F/G runs; it is not part of the native gateway data path.

See [runtime setup](docs/runtime.md), [architecture](docs/architecture.md), the [experiment protocol](docs/experiment.md), and the [lookahead design](docs/lookahead.md) before running a live experiment.

## Validation safeguards

- Model identity is checked separately for the requested model, Router-selected model, and response model. Router responses must be `upstream`; invalid responses stop the run.
- SSE `error` events fail the request even after partial content and `[DONE]`; dual-model runs reject identical provider model IDs before sending requests.
- Cache reports distinguish planned, attempted, successful, and failed requests. Failed or incomplete runs retain raw records but suppress aggregate cache/token/latency metrics.
- Request records distinguish transport success, model identity, generation completion, and cache observability. SSE first/last-event timing is collected while reading the stream; it is not a measurement of server-side reasoning duration.
- Per-model reports separate non-zero-hit probability and conditional cached amounts from the unconditional token-weighted hit rate.
- Dry-run output and `run.json` include the effective non-sensitive experiment configuration; credentials are never recorded.
- Router-only verification rejects missing or incompatible direct baselines before sending a request.
- Docker integration uses a unique container name, owner label, dynamic ports, and temporary directories; it does not modify user runtime state.

## Development

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

See the [contribution guide](CONTRIBUTING.md) for reproducibility and data handling. For a walkthrough of the metric definitions and import format, see the [Chinese guide](README.zh-CN.md).
