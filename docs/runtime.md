# Step Router runtime

[Project overview](../README.md) · [Architecture](architecture.md) · [Experiment protocol](experiment.md)

**Lightweight Step Plan routing for Coding Agents and development, built on official vLLM Semantic Router. Offline research tools remain separate from the online path.**

Step Router is an independent research prototype for comparing `step-5` and `step-3.7-flash` under multi-turn, long-context agent workloads. It provides a lightweight offline policy lab, a single streaming API client, a reproducible cache experiment engine, and operational integration with the official vLLM Semantic Router `v0.5.0` image.

No real model request is required for development or tests. Mock and dry-run modes are explicitly labeled and never presented as observations.

## Quick start

Use Python 3.12. The offline demo needs only the standard library; router commands need the declared PyYAML dependency.

```bash
git clone https://github.com/Zi-Yi-Ming/step-router.git
cd step-router
python -m pip install -r requirements.txt
python -m step_router demo
python -m step_router decide --complexity 0.2 --prompt 31000 --step-cached 30000 --output 32
```

The demo writes an interactive HTML report under `results/demo-*/report.html`.

| Command | Requirements |
| --- | --- |
| `python -m step_router demo` | Python 3.12; offline |
| `python -m step_router router start` | Python 3.12, PyYAML, a usable Docker daemon, and `STEP_PLAN_API_KEY` |
| `python -m step_router router start --profile messages` | Same as `start`; enables native Anthropic Messages |
| `python -m step_router router status` | Docker; does not read `.env` |

Optional offline configuration validation is separate from startup:

```bash
python -m step_router router validate
```

`router validate` runs `vllm-sr config validate --offline` and requires the host-side `vllm-sr` 0.5.0 CLI. It does not start Docker or require a real Step Plan key, and it is not a prerequisite for `router start`. `router start` renders the configuration and runs the official Docker image directly without that CLI.

Start and inspect the router:

```bash
python -m step_router router start
python -m step_router router status
```

A successful `start` means the container was created, not that the service is ready. Check local HTTP readiness:

```bash
curl -fsS http://127.0.0.1:8899/v1/models
```

```powershell
Invoke-RestMethod http://127.0.0.1:8899/v1/models
```

The returned model list should contain `step-router`. If the container was just started, wait and retry. This check only proves that the local HTTP service and entrypoint are reachable; it does not prove that the upstream API Key is valid or that a real model request will succeed.

## Router profiles

`openai` is the default. Omitting `--profile` is equivalent to `--profile openai`; existing OpenAI clients keep using `/v1/chat/completions`. `messages` enables the native Anthropic Messages listener API at `/v1/messages`.

```bash
python -m step_router router validate
python -m step_router router validate --profile openai
python -m step_router router validate --profile messages
python -m step_router router start --profile messages
```

`start` and `validate` resolve the same profile and call the same renderer. Invalid profile names are rejected. Both render the single `config/router.yaml` template to the filename required by the Docker command, `config/router.runtime.yaml`, after the existing endpoint, model identity, duplicate-key, and backend checks.

| Field | `openai` | `messages` |
| --- | --- | --- |
| Listener API | Chat Completions (default) | `apis.messages: {}` |
| Model `api_format` | `openai` | `messages` |
| Backend provider | `openai-compatible` | `anthropic-compatible` |
| Auth | Default Bearer authorization | `header: x-api-key`, `prefix: ""` |
| Credential reference | `STEP_PLAN_API_KEY` | `STEP_PLAN_API_KEY` |

Both profiles retain the same entrypoints, recipes, native Keyword/Conversation/Context signals, priorities, default model, explicit aliases, and conservative tool-loop upgrade. `STEP_PLAN_PROTOCOL` remains only the HTTP/HTTPS scheme. The upstream base URL must remain `https://api.stepfun.com/step_plan/v1`; Messages then targets `/step_plan/v1/messages`. Using `/step_plan` would target `/step_plan/messages` and return 404.

For Step Code, manually configure:

```text
Protocol: Anthropic Messages
Base URL: http://127.0.0.1:8899/v1
Model: step-router (or step-5-explicit / step-3.7-flash-explicit)
```

No Step Code global configuration is read or modified. A running instance serves one profile; stop it before switching. The profile does not provide simultaneous OpenAI and Messages backend profiles in one instance.

For everyday Step Code use, the `sr` launcher automates this setup with an isolated configuration, automatic Router startup, readiness checks, and session restore. See [Step Code launcher](step-code.md).

## CLI

Existing commands are preserved:

```bash
python -m step_router demo
python -m step_router decide --help
python -m step_router smoke --target direct
python -m step_router smoke --target router
python -m step_router probe --target direct --size-k 8
python -m step_router probe --target router --size-k 8 --policies
python -m step_router report path/to/cache-experiment.jsonl
```

`smoke` and `probe` are dry runs unless `--live` is supplied. Live calls are serial, do not follow redirects, do not retry automatically, and stop on the first failure.

### Runtime commands

Offline checks do not send provider requests:

```bash
python -m step_router verify --check-only
python -m step_router cache --dry-run --context-tokens 8192
python -m step_router cache --mock --context-tokens 8192
```

The following commands make live calls when configured and can consume Step Plan quota:

```bash
python -m step_router verify --direct-only --model both --stream
python -m step_router verify --router-only --model both --stream
python -m step_router cache --target direct --context-tokens 8192 --repeats 1 --stream
python -m step_router cache --target router --context-tokens 8192 --repeats 1 --stream
```

After finishing client requests, stop and remove the container:

```bash
python -m step_router router stop
```

Router lifecycle notes:

- `start` and `validate` read `.env`; `status` and `stop` do not.
- `start` and `validate` default to the OpenAI profile; `--profile messages` opts into native Messages.
- `validate` can use a validation-only key and does not require a real credential.
- `validate` is optional and is not a prerequisite for `start`.
- `start` requires `STEP_PLAN_API_KEY` and passes it to the container by environment-variable name.
- CLI-started containers carry `step_router.owner=step-router`. `stop` verifies the container name, owner label, image, and full container ID before stopping or removing it.
- Older containers without the owner label are not removed automatically. Inspect and migrate them manually only after confirming ownership.
- A successful `start` means the container was created; service readiness is not checked.
- `status` reports Docker container state, not HTTP service readiness. Use `/v1/models` to check local HTTP readiness before sending requests.

## Credentials

Set the key in the current Bash session:

```bash
export STEP_PLAN_API_KEY="your-step-plan-key"
```

Or initialize the ignored local `.env` file from PowerShell with hidden input:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/init_credentials.ps1
```

You can also copy `.env.example` to `.env` and fill `STEP_PLAN_API_KEY` manually. A real key is required for `router start` and live Step Plan calls; offline validation can use a validation-only value.

Rules:

- Process environment variables override `.env`.
- `.env` and `.env.*` are ignored by Git.
- Keys are never written to YAML, command arguments, reports, or logs.
- Docker receives the Key at runtime with `-e STEP_PLAN_API_KEY`.
- Direct requests are restricted to `https://api.stepfun.com/step_plan/v1`.
- Ordinary paid API paths are rejected.
- Local verification uses only the optional `STEP_ROUTER_API_KEY` for the loopback gateway. The gateway reads its own provider key from its runtime environment.
- Research keys and Step Plan keys are separate. The client does not fall back to `STEPTHESIS_API_KEY`.
- The integration test uses a dummy key with a local mock server on a dynamically selected loopback port.
- Step Code credential files are never read.

## vLLM Semantic Router

The project uses the official stable runtime image for `router start`:

- Image: `ghcr.io/vllm-project/semantic-router/vllm-sr:v0.5.0`
- Host CLI: `vllm-sr` 0.5.0, required only by `router validate`
- Audited upstream checkout commit: `c0f9cd78f2b98a755d35aed97d2bb61c5aa4eadf`
- Audited remote `main`: `d7b6cb690ede3902d5ed486abf032c503b86a9d7`

The upstream source tree is not copied into this repository. `config/router.yaml` is a canonical v0.5 template rendered to `config/router.runtime.yaml` at runtime.

Entrypoints:

- `step-router` → `native-routing` → native Keyword/Conversation/Context rules → `step5` or `step37-flash`
- `step-5-explicit` → `step5-static` → `step-5`
- `step-3.7-flash-explicit` → `flash-static` → `step-3.7-flash`
- `stepthesis/step5` → `step5-static` → `step-5`
- `stepthesis/step37-flash` → `flash-static` → `step-3.7-flash`
- `step-router-v2` → default recipe, still fixed to Step 5 for historical experiment compatibility
- `vllm-sr/auto` → default recipe, still fixed to Step 5 for historical experiment compatibility

The raw names `step-5` and `step-3.7-flash` are provider model IDs. Semantic Router v0.5.0 does not allow an entrypoint to reuse a configured backend model or provider model ID, so the explicit entrypoints use the `-explicit` suffix.

Router offline validation requires `vllm-sr` on `PATH`, in a repository-local virtual environment, or selected by `VLLM_SR_BIN`:

```bash
VLLM_SR_BIN=/path/to/vllm-sr python -m step_router router validate
```

## Experiment groups

| Group | Policy | Four-turn trajectory |
| --- | --- | --- |
| A | Always Step 5 | S S S S |
| B | Always Flash | F F F F |
| C | Switch out and back | S S F S |
| D | Alternate | S F S F |
| E | Preset per-turn complexity | S F F S |
| F | Complexity threshold + prefix-cost estimate | dynamic |
| G | Complexity threshold + prefix-cost + one-step cache lookahead | dynamic |

E, F, and G are research prototypes. No classifier is trained and no performance advantage is claimed. Defaults are A–D (16 requests at one repeat), or A–F (24) with `--policies`. G is never implicit; select it explicitly with `--groups G` or an A–G list (28 requests at one repeat).

## Cache experiment

`step_router.cache` is the single cache experiment engine used by `cache` and `probe --live`.

Features:

- 8K, 16K, 32K, and 64K context targets;
- configurable repeats;
- deterministic public context and independent prefix IDs per group/repeat;
- append-only history with stable serialization;
- fixed or model-generated assistant history for controlled replay;
- deterministic tool-output insertion at selected turns;
- optional reasoning effort, omitted by default;
- independent transport, identity, completion, and cache-observability checks;
- per-model conditional and unconditional cache statistics;
- pre-routing F-group input estimates that include appended messages and tool output without double-counting history;
- G-group one-step lookahead with configurable retention, return probability, output estimates, and switch threshold;
- effective non-sensitive configuration in dry-run output and `run.json`.
- serial execution and recorded request intervals;
- direct or Router target;
- mock and dry-run modes;
- JSONL, CSV, Markdown, and HTML reports.

Overall cache hit rate is:

```text
sum(cached_tokens) / sum(prompt_tokens)
```

It is not the arithmetic mean of per-request hit rates. Missing cache fields remain `null`; latency is never used to invent a cache hit.

See [docs/experiment.md](experiment.md) for the full protocol and metric definitions.

## Architecture

See [docs/architecture.md](architecture.md) for module boundaries, data flow, schema, and security model.

## Tests and integration

```bash
python -m unittest discover -s tests -v
python -m compileall -q step_router scripts tests
python -m step_router router validate
python scripts/integration_mock.py
python scripts/integration_mock.py --profile messages
python scripts/integration_mock.py --profile openai --policy baseline --evidence-dir <dir>
python scripts/integration_mock.py --profile openai --policy lightweight-dev --evidence-dir <dir>
python scripts/integration_mock.py --profile messages --policy baseline --evidence-dir <dir>
python scripts/integration_mock.py --profile messages --policy lightweight-dev --evidence-dir <dir>
```

`integration_mock.py` supports `--profile openai|messages`, `--policy baseline|lightweight-dev`, and `--evidence-dir <dir>`. It uses the official v0.5.0 image that must already exist locally (`--pull=never` is passed to `docker run`; it never pulls or builds), starts a local mock Step Plan backend with a dummy key on dynamic loopback ports, verifies the selected profile and policy against the rendered configuration, then cleans up the container and runtime config. It never reads real credentials and sends zero real Step Plan requests.

- **Messages:** runs the six base Messages checks (`/v1/messages` JSON and complete SSE text-event sequences, dynamic routing, both explicit aliases, `/step_plan/v1/messages` path preservation, `x-api-key` fingerprint propagation, stable `x-session-affinity` within the checked tool loop, and `tool_result.is_error=true` with matching assistant `tool_use` and user `tool_result` history) and the full 100-case dev matrix (original 62 + R1 26 + R5 12) with a hard Mock POST budget of 6 + 100 = 106. It skips OpenAI-only legacy checks (connectivity, the old 53 routing cases, tool loop, stream checks) and cache experiments; skipped report fields are `null`. Session-affinity preservation is not task-level Hold.
- **OpenAI:** runs connectivity (4 requests), the original 53 routing cases, the 2-request tool loop, 3 streaming checks, and the full 100-case dev matrix (162 Mock POSTs expected with the current fixture), with strict message/tool transit and tool-argument schema validation against the declared request. Its final A–G cache regression is a separate Python in-process `_mock_transport` run (28 requests): it validates experiment instrumentation and mock provenance, does not traverse the Router container or Mock HTTP server, and is reported separately from Router upstream requests.
- **Dev matrix policies:** `--policy baseline` checks frozen baseline expectations; `--policy lightweight-dev` applies the candidate overlay for explicit candidate evaluation. The matrix is reported as `original`, `r1`, and `r5` groups, and the MatrixStatistics `by_group` buckets keep the old 88 cases separate from the R5 additions.

### Evidence levels

- **Executed offline:** configuration-rendering unit tests and local Mock/loopback tests.
- **Executed with the official Router image and local Mock:** R5.1 executed all four combinations (Messages/OpenAI × Baseline/Candidate) for the 100-case dev matrix: each Messages run used 106 accepted Mock POSTs (6 base + 100 matrix, 0 rejected, hard limit 106); each OpenAI run used 162 Mock POSTs (4 connectivity + 53 legacy routing cases + 2 tool loop + 3 stream checks + 100 matrix) plus 28 separate in-process cache mock requests. All four runs passed 100/100 dev-matrix cases and cleaned up their container and Mock process. R3 historically executed the 88-case matrix under both policies. These runs validate protocol, routing headers, accounting, and Mock backend behavior; they are not real Step Plan evidence.
- **Independent in-process validation:** the OpenAI A–G cache mock completes 28 requests without traversing the Router container or Mock HTTP server.
- **Executed with the real Step Code CLI:** historical direct-Mock launcher checks passed 38 checks with CLI `0.1.3`. The current official-Router-image run passed 6 cases with 7 model POSTs: real read-tool success, fixed Flash restore after the tool loop, auto restore, three-layer no-key reuse of an existing compatible Router, configuration-mismatch rejection, and confirmed identity-bound cleanup. The earlier no-key false positive is not used as evidence. See [step-code.md](step-code.md).
- **Executed with the real Step Code CLI and real Step Plan:** non-interactive `--print`, default reasoning effort, Step Code CLI `0.1.3`, official Router v0.5.0. Covered fixed Step 5, fixed Flash, Auto → Step 5, Auto → Flash, a real Flash read-tool call with tool-result follow-up, same-session `-c` restore after the tool loop, switching back to Auto, Auto preference restore with cross-model selection, second-terminal no-key reuse of an existing Router, and partial Auto tool loops/cross-model continuity (Auto T1 Flash→Step 5 tool loop, Auto T2 restored-session multiple tool calls, Auto T3 restored-session cross-model selection). Auto and fixed Step 5 use adaptive thinking; fixed Flash keeps its default budget-based thinking request shape. The real HTTPS upstream request body was not directly observed; Router v0.5.0 may surface Step Plan errors as a generic HTTP 400.
- **Not executed:** interactive TTY Step Code sessions, long-running stability, broad complex real daily coding tasks, arbitrary tool/cross-model history continuity, automatic reasoning-effort scheduling, cache-aware dynamic routing benefits, and cost, latency, or task-success benefits.
- **Historical evidence, separate from current profile validation:** Phase 5D-1C reported real Step Plan/Step Code Messages results. Those results are not a validation pass for this product version; the real HTTPS upstream body was not directly observed, and one historical resume produced an empty answer despite exit 0 and HTTP 200.

## Security and ignored artifacts

Never commit:

- `.env` or any API Key;
- real request/response logs;
- `results/` artifacts;
- `config/router.runtime.yaml`;
- upstream source checkouts;
- model weights;
- Docker temporary files.

The repository contains no credentials or raw real-provider request/response logs. Research reports describe synthetic or mock-backed evaluations and state their limits.

## Known limitations

- The supported runtime path runs the official Linux Router image through Docker; no host-side `vllm-sr serve` process is required.
- The management API is not published by the default container command, avoiding host port 8080 conflicts.
- Non-streaming requests cannot provide true TTFT.
- Cache statistics are provider-specific and may be absent.
- E/F/G policies use preset complexity and prefix-length estimates, not learned classifications.
- `step-router-v2` remains a fixed Step 5 baseline; use `step-router` for native dynamic routing.
- The native baseline is deterministic rule routing, not a trained semantic classifier.
- Automatic `step-router` routing is mock-validated for client `reasoning_effort` values `low`, `medium`, and `high`. v0.5.0 has no native request-effort signal that can safely keep `xhigh` and `max` away from Flash; use `step-5-explicit` for those values. Auto and fixed Step 5 use adaptive thinking; fixed Flash keeps its default budget-based thinking request shape; no automatic reasoning-effort scheduling is implemented.
- Official Semantic Router v0.5.0 does not decode some Step Plan error envelopes and may surface upstream errors as a generic HTTP 400.
- Both profiles are validated against the official Router image with a local Mock upstream. The `sr` launcher is validated offline, with the real CLI against a direct local Mock, with the real CLI plus official Router image plus local Mock, and with the real CLI plus official Router image plus real Step Plan (non-interactive `--print`, default reasoning effort). Fixed Flash/Step 5 and Auto → Step 5/Flash calls, a Flash read-tool follow-up, and partial Auto tool loops/cross-model continuity (Auto T1/T2/T3) passed; interactive TTY sessions, long-running stability, broad complex daily coding tasks, arbitrary tool/cross-model histories, and cost/latency/task-success benefits remain unvalidated; historical Phase 5D-1C evidence is separate.
