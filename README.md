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
- `sr` launcher: run the native Step Code CLI through Step Router from any project directory with isolated configuration, automatic Router startup, and session restore.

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

## Step Code launcher (`sr`)

`sr` starts the native Step Code CLI through the Messages-profile Router from any project directory. It needs Python 3.12, the Step Code CLI (`step`), a running Docker daemon with the official Router image already present, and a Step Plan API key.

One-time setup (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/init_sr_credentials.ps1
powershell -ExecutionPolicy Bypass -File scripts/install_sr.ps1
# add the printed directory to PATH yourself, then open a new terminal
```

`init_sr_credentials.ps1` accepts an optional `-ProductHome <dir>` (otherwise `STEP_ROUTER_HOME`, then `%LOCALAPPDATA%\StepRouter`), writes `.env` atomically, preserves unrelated lines and line endings, and works in Windows PowerShell 5.1 and PowerShell 7. `install_sr.ps1` refuses to overwrite an unrelated `sr` command or unowned files and never edits PATH or the profile.

Daily use from any project directory:

```text
sr                       # new session, automatic routing (default)
sr --model auto          # explicit automatic routing
sr --model step5         # fixed Step 5
sr --model flash         # fixed Step 3.7 Flash
sr -c                    # resume the most recent Step Router session here
sr -r                    # native Step Code session selector
sr --session <id>        # resume a specific Step Router session (id or unique prefix)
sr -c --model step5      # resume and switch model
sr doctor                # read-only diagnostics, no model requests
sr stop                  # stop the Router container owned by sr
```

`-c` and `--session <id>` restore the saved router model (auto stays auto; fixed Step 5/Flash choices persist, including explicit switches made while restoring, such as `sr -c --model flash`). `--session` accepts a session id or unique prefix from the current project, never a file path. `-r` opens the native selector, restores history, and uses automatic routing unless `--model` is given.

The original `step` command keeps its own account, configuration, models, and history. `sr` uses an isolated namespace under `%LOCALAPPDATA%\StepRouter` (override with `STEP_ROUTER_HOME`): its own Step Code provider `step-router-local`, its own `auth.json`, and native per-project session directories (`p-<hash>`, so paths like `foo-bar` and `foo\bar` cannot collide). Every CLI child process (launch, `doctor` version probe, model discovery) is built by one isolated environment that drops inherited `STEP_*`/`STEPCODE_*` variables; `sr` never reads or copies `~/.stepcode/auth.json`, never writes to `~/.stepcode`, and never reads the current project's `.env` as a Router credential. User-level MCP servers, Skills, extensions, and historical sessions from the original Step Code are not inherited. `sr` disables the native multi-agent workflow capability (`STEP_DISABLE_WORKFLOW=1`) because its trailing system reminder would hide the user prompt from the Router's keyword signal; `step` is unaffected.

The Router container (`step-router-messages`) is shared between terminals and projects, starts automatically when needed, is never pulled automatically, and stays running after a session exits. Each start carries a random attempt label and is cleaned up only by full container ID plus that label; `sr stop` only removes a container whose name, labels, image, full ID, and explicit `127.0.0.1` port mapping match. See [Step Code launcher](docs/step-code.md) for configuration layout, lifecycle, cleanup levels, and compatibility details.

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

### Experimental candidate policy

The production default remains the Baseline `native-routing` recipe. An experimental candidate overlay (`config/policies/lightweight-dev.yaml`) is available only for explicit evaluation through `render_config(..., policy="lightweight-dev")` and `scripts/integration_mock.py --policy lightweight-dev`; `sr`, `router start`, and `router validate` still use Baseline and the existing public model IDs and aliases are unchanged.

In synthetic dev fixtures and official-image local Mock checks, the candidate uses keyword rules to route self-contained tasks such as drafting a commit message or listing inline defaults to Flash. Complex work, long context, conversation history, active tool loops and explicit file operations stay on Step 5. Explicit model aliases keep their requested model. In a small live Step Plan comparison (R4), the candidate reduced Step 5 requests and Step 5 token usage, but total CLI tokens increased and the four light tasks took 25.75% longer in aggregate. The run does not establish a consistent latency, cost, quota or quality benefit. See [native routing](docs/native-routing.md) for the rules, fixtures and limitations.

## Research & Evaluation
The repository also includes offline cache experiments and synthetic semantic-routing evaluations. They are research tools, not production guarantees.

- [Three-model comparison: Kai, Vela, and Pico](docs/decision-model-comparison.md) — latest evaluation report.
- [Semantic routing evaluation](docs/semantic-routing-evaluation.md).
- [Cache experiment protocol](docs/experiment.md).
- [One-step lookahead design](docs/lookahead.md).
- [Architecture](docs/architecture.md).

Kai, Vela, and Pico are experimental candidates, not the default online routing policy. Historical Native E2E latency data is marked `unverified` where applicable. The repository does not claim confirmed real-API cost savings, improved Coding Agent success rates, or confirmed cache benefits.

## Documentation
- [Step Code launcher (`sr`)](docs/step-code.md).
- [Runtime setup and credentials](docs/runtime.md).
- [Native routing rules, headers, and examples](docs/native-routing.md).
- [Contribution guide](CONTRIBUTING.md).

## Validation
Both `openai` and `messages` profiles pass integration tests against the official vLLM Semantic Router v0.5.0 image with a local Mock upstream.

- Messages covers dynamic routing, both explicit aliases, JSON/SSE, tool-error history, session affinity, and authentication propagation.
- OpenAI passes the existing 53 routing cases plus connectivity, tool-loop, and streaming regressions.
- In R5.1, both profiles passed all 100 development cases (62 original, 26 from R1 and 12 from R5) with each policy (`baseline` and `lightweight-dev`). The local Mock accepted 106 POSTs and rejected 0 per Messages run. Each OpenAI run recorded 162 HTTP POSTs, matching the expected count. None of the four runs called Step Plan.
- The A–G cache mock is a separate in-process check and does not traverse the Router or Mock HTTP server.

Step Code launcher (`sr`) verification levels:

- Offline unit and loopback tests cover configuration rendering, isolated CLI environments, CLI path/argument handling, controlled-mode capability checks, doctor checks, mocked Docker/HTTP, session/model persistence, and PowerShell wrappers.
- Real Step Code CLI `0.1.3` + local Mock through the production launcher covers model/provider mapping, automatic/override restore persistence, colliding project directories, `--session` validation, doctor isolation, tool loop, and no legacy credential migration.
- Real Step Code CLI + official Router image + local Mock covers successful read-tool execution, fixed Flash restoration after the tool loop, switching back to Auto and restoring it, no-key reuse of an existing Router, configuration-mismatch rejection, and confirmed cleanup.
- Real Step Code CLI `0.1.3` + official Semantic Router v0.5.0 + real Step Plan (non-interactive `--print`, default reasoning effort) covers fixed Step 5 and fixed Flash, Auto → Step 5 and Auto → Flash, a real Flash read-tool call with tool-result follow-up, same-session `-c` restore, switching back to Auto, Auto preference restore with cross-model selection, and second-terminal no-key reuse. Partial real non-interactive Auto tool loops and cross-model continuity were also exercised: Auto T1 routed `flash-simple` → Flash read → `step5-tool-loop` → Step 5 follow-up; Auto T2 restored the same session for multiple tool calls and tool-loop follow-ups; Auto T3 restored the session, kept Auto routing, selected Flash after the previous Step 5 turn, and reused the Router without a key. This does not cover arbitrary tools or arbitrary cross-model histories. The real HTTPS upstream request body was not directly observed, and Router v0.5.0 still reports some Step Plan errors as a generic HTTP 400.
- Single-run comparisons of lightweight code-reading and README-editing tasks across fixed Flash, fixed Step 5, and Auto are directional evidence only; they are not a production performance, cost, or quality guarantee.

Not verified for this version: interactive TTY sessions, long-running stability, broad complex real engineering tasks, arbitrary tool/cross-model history continuity, automatic reasoning-effort scheduling, cache-aware dynamic routing benefits, and cost, latency, or task-success benefits. Historical Phase 5D-1C results remain separate prior evidence.

## Limitations
- Independent product; not an official StepFun service.
- Auto and fixed Step 5 use adaptive thinking; fixed Flash keeps its default budget-based thinking request shape. `xhigh`/`max` effort mapping is advertised only by fixed Step 5. No automatic reasoning-effort scheduling or cache-aware online routing is implemented.
- Synthetic evaluation labels do not measure real answer quality, task success, cost savings, or cache benefits.
- `sr` disables Step Code's multi-agent workflow capability and does not inherit original `~/.stepcode` MCP, Skills, extensions, or sessions. Normal mode still discovers shared `.agents`/`.claude` skills and project context files; `STEP_ROUTER_CONTROLLED_ENV=1` opts into disabling them, and both launch and `sr doctor` check the required CLI support before proceeding. Controlled mode redirects CLI child `HOME`/`USERPROFILE`/XDG/`APPDATA` directories into the product root and still honors explicit `--extension` paths; it is not a file-path sandbox, and `--tools` limits tool names, not paths.
- `sr -r` restores history but falls back to automatic routing unless `--model` is given, because the native selector picks the session after launch.
- A project accessed through a different path spelling (for example a moved/renamed directory or a junction) starts with its own per-project session directory.
- Official Semantic Router v0.5.0 does not decode some Step Plan error envelopes and may surface upstream errors as a generic HTTP 400.
- Real Step Plan validation used non-interactive `--print` and default reasoning effort. Fixed Flash/Step 5 and Auto → Step 5/Flash calls, a Flash read-tool follow-up, and partial Auto tool loops/cross-model continuity passed; interactive TTY sessions, long-running stability, broad complex engineering tasks, and arbitrary tool/cross-model histories remain separate validation targets.
- No evidence yet of reduced cost, latency, or improved task success from routing.
- The R5 candidate protection rules were verified offline and with the official Router image plus a local Mock; they were not rerun against real Step Plan.
