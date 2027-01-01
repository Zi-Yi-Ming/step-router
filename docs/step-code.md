# Step Code launcher (`sr`)

[Project overview](../README.md) · [Runtime](runtime.md) · [Native routing](native-routing.md)

`sr` runs the native Step Code CLI through Step Router from any project directory. It keeps an isolated Step Code configuration, starts or reuses the Messages-profile Router container, waits for real HTTP readiness, and hands the terminal to the unmodified Step Code CLI.

```text
your project directory
        ↓
sr launcher (Python)
        ↓
native Step Code CLI (step)
        ↓
http://127.0.0.1:8899/v1/messages
        ↓
official vLLM Semantic Router v0.5.0
        ↓
Step Plan (Step 5 / Step 3.7 Flash)
```

The launcher does not implement a model proxy, does not modify Step Code, and does not change the Router recipes. Model selection stays inside Semantic Router.

## Prerequisites

- Python 3.12.
- Step Code CLI (`step`) installed and on `PATH`, or selected with `STEP_ROUTER_STEP_CLI`.
- A running Docker daemon and the official Router image already pulled:
  `ghcr.io/vllm-project/semantic-router/vllm-sr:v0.5.0`. The launcher never pulls or builds images.
- A Step Plan API key.

## One-time setup

Store the Step Plan key in the Step Router product directory with hidden input (the key is never echoed):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/init_sr_credentials.ps1
```

This writes `%LOCALAPPDATA%\StepRouter\.env`. The path order is: explicit `-ProductHome <dir>`, then `STEP_ROUTER_HOME`, then `%LOCALAPPDATA%\StepRouter`. Existing unrelated `.env` lines and comments are preserved, the write is atomic, duplicate `STEP_PLAN_API_KEY` entries are collapsed to one, and the file keeps its line endings and UTF-8 encoding. Works in Windows PowerShell 5.1 and PowerShell 7.

A process environment variable `STEP_PLAN_API_KEY` still takes priority. The repository's `.env` is used only as a last fallback; the current project's `.env` is never read as a Router credential. Set `STEP_ROUTER_DISABLE_ENV_FILES=1` to disable both `.env` fallbacks completely.

Place the `sr` short command on `PATH` (explicit and optional; nothing is changed automatically):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_sr.ps1
```

The installer writes two small wrappers into `%LOCALAPPDATA%\StepRouter\bin` (override with `-TargetDir`), refuses to overwrite an unrelated existing `sr` command or unowned files, and prints the PATH line to add yourself. It never edits PATH, the PowerShell profile, or the registry.

Uninstall only the `sr` command wrappers:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_sr.ps1 -Uninstall
```

## Daily use

```text
sr                         # new session with automatic routing (default)
sr --model auto            # explicit automatic routing
sr --model step5           # fixed Step 5
sr --model flash           # fixed Step 3.7 Flash
sr -c                      # resume the most recent Step Router session here
sr -r                      # open the native Step Code session selector
sr --session <id>          # resume a specific Step Router session (id or unique prefix)
sr -c --model step5        # resume and switch to fixed Step 5
sr doctor                  # read-only diagnostics, no model requests
sr stop                    # stop the Step Router service container
sr --help
```

Other options and messages are passed through to Step Code (`-p/--print`, `--name`, `--thinking`, `--approval-mode`, `--tools`, `--no-tools`, ...). Options that would bypass the Router are rejected before anything starts: `--provider`, `--api-key`, `--models`, `--session-dir`, `--fork`, `--session-file`. Only one of `-c`, `-r`, and `--session` may be used.

`--session` accepts a Step Router session id or a unique id prefix from the current project. File paths are rejected; `--session ./path.jsonl` or `--session C:\...` fails with a clear message. `--fork` is not supported.

`python -m step_router code ...` runs the same launcher from a checkout. `scripts/sr.py` (used by the wrappers) always loads `step_router` from this repository, so a project-local `step_router` module cannot shadow it. The CLI keeps the original working directory, receives the terminal directly, and its exit code is passed through. The wrappers work from paths containing spaces and non-ASCII characters.

The original `step` command is untouched. `step` keeps its own account, configuration, models, and history.

## Models and provider mapping

The launcher registers one isolated Step Code provider, `step-router-local`, which never replaces the built-in `step` provider:

| `sr --model` | Router model | Display name | Notes |
| --- | --- | --- | --- |
| `auto` (default for new sessions) | `step-router` | Step Router Auto | Native rule routing; adaptive thinking; no `xhigh`/`max` effort advertised |
| `step5` | `step-5-explicit` | Step 5 (Routed) | Fixed Step 5; adaptive thinking (`forceAdaptiveThinking`) and `xhigh`/`max` effort |
| `flash` | `step-3.7-flash-explicit` | Step 3.7 Flash (Routed) | Fixed Flash; default budget-based thinking (no `forceAdaptiveThinking`) |

Provider settings: `api: anthropic-messages`, `baseUrl: http://127.0.0.1:8899/v1` (Step Code appends `/messages`), and a non-sensitive local placeholder key. The real Step Plan key is only given to the Router container.

Conservative model declarations (not a measurement of upstream limits): `input: ["text"]`, `contextWindow: 128000`, `maxTokens: 16384` — Step Code's own defaults for custom providers. Anthropic compatibility flags: `supportsEagerToolInputStreaming=false`, `supportsLongCacheRetention=true`, `sendSessionAffinityHeaders=true`, `supportsCacheControlOnTools=true`, `supportsTemperature=false`. `forceAdaptiveThinking=true` is set for Auto and fixed Step 5; fixed Flash keeps the default budget-based thinking request shape. `xhigh`/`max` mapping is advertised only by fixed Step 5, and no automatic reasoning-effort scheduling is implemented.

## Isolated configuration

Default product root: `%LOCALAPPDATA%\StepRouter` on Windows (`$XDG_DATA_HOME/step-router` on POSIX). Override it with `STEP_ROUTER_HOME` (used by tests and portable setups).

```text
<product root>/
  .env                         # optional product credential file (init_sr_credentials.ps1)
  step-code/
    step-router.config.json    # STEPCODE_CONFIG_PATH: managed provider + CLI/user settings
    config.toml                # created by Step Code (settings, MCP)
    auth.json                  # created by Step Code (stays without a Step account credential)
    models-store.json          # created by Step Code
    agent/
      sessions/p-<hash>/*.jsonl # native per-project sessions (one directory per project)
  runtime/
    config/router.runtime.yaml # rendered Messages profile (contains no key)
    session-models.json        # minimal per-session preference + recovery-guard metadata
    step-router.lock           # cross-process lock
```

The launcher manages only the `providers` section of `step-router.config.json` (the `step-router-local` entry). Other fields written by Step Code or by the user — `activeModel`, `defaultProvider`, `defaultModel`, `tools`, `feedback`, permissions, theme, MCP — are preserved. Writes are atomic (temp file + replace) and idempotent: unchanged configuration is not rewritten. Two terminals starting at once are serialized by a lock file.

Conflict handling: invalid JSON, a non-object document, or extra providers in `providers` are reported with a repair hint; the file is never silently overwritten.

Not modified: `~/.stepcode/models.json`, `~/.stepcode/config.toml`, `~/.stepcode/auth.json`, `~/.stepcode/agent/`, existing sessions, MCP, Skills, extensions, and the current project's existing `.stepcode/` configuration. Project-level context and project rules still work. In normal mode, the CLI can still discover shared skills from `~/.agents/skills` and `~/.claude/skills` (including ancestor directories of the project) and project `AGENTS.md`/`CLAUDE.md` context files; these are not part of the isolated Step Code storage.

Trade-offs: user-level MCP servers, Skills, extensions, and historical sessions from the original `~/.stepcode` storage are not inherited. Shared skill directories (`.agents/skills`, `.claude/skills`) and project context files are still discovered in normal mode; use the controlled environment below when a run must disable them. They can be added inside the isolated environment if desired.

### CLI behaviors handled by the launcher

Verified against the installed CLI (version `0.1.3`):

- Every CLI child process (normal launch, `doctor` version probe, model discovery) is built by one shared environment builder: all inherited `STEP_*`, `STEPCODE_*`, `STEPTHESIS_*`, `STEPFUN_*`, `STEPCLI_*` and `AI_AGENT` variables are removed, then the isolated values are set. Normal development variables (`PATH`, proxies, Git, Python, Node.js) are preserved.
- `STEPCODE_CONFIG_PATH` supplies the provider and also satisfies the blank interactive login gate (the provider carries a literal non-sensitive placeholder key), so `sr` never opens the Step Code login screen and never uses the original account.
- `STEPCODE_AUTH_PATH`, `STEPCODE_LEGACY_AUTH_PATH` and `STEPCODE_STORAGE_ROOT_DIR` point inside the product root. Without them, the CLI's legacy credential migration would copy `~/.stepcode/auth.json` into the isolated store, and plugin/marketplace discovery would read `~/.stepcode`. With them, no user credential, plugin, or marketplace is read or copied. The `doctor` version probe runs in its own temporary namespace with the same isolation and is removed afterwards.
- `STEP_ROUTER_CONTROLLED_ENV=1` opts into a controlled environment for isolated runs (normal mode is unchanged). Both the launcher and `sr doctor` probe the installed CLI `--help` for exact option names `--no-skills`, `--no-extensions`, `--no-prompt-templates`, and `--no-context-files`; if any is missing or the probe fails, launch/doctor refuse or fail instead of falling back. For the CLI child only, it adds those flags and redirects `HOME`, `USERPROFILE`, `XDG_CONFIG_HOME`, `XDG_DATA_HOME`, `XDG_CACHE_HOME`, `APPDATA`, and `LOCALAPPDATA` (plus `HOMEDRIVE`/`HOMEPATH` on Windows) into `<product root>/step-code/controlled-home`. Explicit `--extension <path>` still loads under `--no-extensions` (for example an acceptance-only tool guard). This mode disables shared skill discovery and project context files; it does not by itself restrict file paths used by allowed tools (`--tools` limits tool names only). A path-level pre-execution guard must be supplied separately when required.
- `STEPCODE_DISABLE_TELEMETRY=1`, `STEPCODE_DISABLE_UPDATE_CHECK=1`, `STEPCODE_DISABLE_TUI_UPDATE_CHECK=1`, and `STEPCODE_DISABLE_PI_SERVICES=1` keep startup offline.
- `STEP_DISABLE_WORKFLOW=1` disables the native multi-agent workflow capability in the isolated environment. The CLI otherwise appends a `<system-reminder>` user message describing that capability after every prompt; Semantic Router's keyword signal evaluates the last user message, so automatic routing would fall back to `step-5-default` instead of routing the user's request. With the workflow capability disabled, the user prompt stays the last user message and the existing Router recipe works unchanged. `/ultracode` and the `workflow` tool are therefore unavailable under `sr`; the original `step` is unaffected.
- Loopback HTTP readiness and `doctor` checks never use inherited HTTP proxies and do not follow redirects. Docker CLI subprocesses do not inherit `STEP_*`/`STEPCODE_*` variables; only `docker run` receives `STEP_PLAN_API_KEY` by name.

## Sessions, project isolation, and model persistence

Sessions use Step Code's native JSONL session manager and per-project session directories. Step Code's own `--<encoded-cwd>--` naming is lossy (`D:\dev\foo-bar` and `D:\dev\foo\bar` collide), so `sr` sets `STEP_CODING_AGENT_SESSION_DIR` to `<agent>/sessions/p-<hash>` where `<hash>` is derived from the normalized absolute project path (case-insensitive on Windows). Each project therefore has its own directory, and Step Code additionally filters sessions by the header `cwd`.

On first use of a project, sessions from the previous encoded directory are copied (not moved) into the new directory only when their header `cwd` matches the current project. A `.legacy-imported` marker makes this compatibility import one-time: deleting an imported target session later does not copy it back from the old directory. Existing session files are never modified or deleted.

Model choice:

- New sessions record their requested router model in the native `model_change` entry (`step-router`, `step-5-explicit`, or `step-3.7-flash-explicit`).
- Assistant messages record the response's `model`, which behind the Router is the upstream model (`step-5`, `step-3.7-flash`). The launcher reads the leaf path of the session (never modifying it) and resolves the requested router model.
- Explicit `--model` choices made while restoring (`sr -c --model flash`, `sr -c --model auto`, ...) are stored in `runtime/session-models.json` keyed by project and session id, containing only the router alias and a timestamp — no prompts, responses, tool results, credentials, or session content. The preference is written only when the CLI exits with code 0 and every turn appended during that invocation reaches a valid final reply. A `toolUse` message must be followed by its tool result and a final reply; unknown stop reasons, truncation, empty appends, failures, cancellation, and non-zero exits do not overwrite the preference.
- Before an explicit restore override starts, the launcher first resolves the session's currently effective model using the normal production precedence, then writes a minimal recovery guard to the same file: the current leaf `model_change` id, that previous resolved alias (or `null` when none was identifiable), the requested alias, and a timestamp. Native JSONL cannot distinguish a successful legacy override from an upstream model produced by a failed override because both appear only as `assistant.model`. If the launch fails, is cancelled, or appends an incomplete turn, the guard restores the previous effective choice instead of allowing new assistant output to change it. The requested alias is never treated as a committed preference by the guard.
- A recovery guard is scoped by project and full session id, is bounded to 100 entries per project, and is cleared only when that same launch successfully commits its preference. Consecutive failed overrides preserve the original protected choice. A later native `model_change` has a different entry id, so interactive model changes supersede the guard. Existing `session-models.json` files without guards and historical sessions without either record retain the legacy assistant-model compatibility path. Older guards that lack `previousResolvedModel` remain readable and use the conservative native `model_change` choice rather than trusting ambiguous assistant output or the failed requested alias.
- Precedence: explicit `--model` for this run > saved preference (when newer than the session's last `model_change`) > an active recovery guard's previous resolved choice > the session's last router `model_change` > legacy assistant-model mapping. Auto sessions stay auto even when the Router routed them to Step 5 or Flash; explicit Step 5/Flash choices persist across later `sr -c`; switching back to auto with `sr -c --model auto` persists too.
- `sr -r` opens the native interactive selector and cannot know the selected session in advance. It restores history, but the model falls back to automatic routing unless `--model` is given (for example `sr -r --model step5`).
- When `-c` selects an existing session, the launcher binds that full session ID for model resolution, native CLI restore, and preference writes. If another terminal creates a newer session while Router startup is waiting, the original selection does not change. If the selected session disappears, launch fails instead of silently switching sessions.
- If a saved session references a model that is not a Step Router model, the launcher prints a warning and explicitly continues with `--model step-router`; it never passes the unknown model to the native CLI or switches to an external provider (the isolated config contains only `step-router-local`). This fallback is not recorded as a user preference. If an explicit override then fails, its recovery guard preserves this effective automatic-routing choice rather than dropping back to an implicit native restore.

## Router lifecycle

The launcher owns one long-lived container, `step-router-messages`, shared by every project and terminal:

- Container labels: `step_router.owner=step-router`, `step_router.purpose=step-code`, `step_router.profile=messages`, `step_router.config_sha256` (a hash of the rendered configuration, no secrets), and a random per-start `step_router.attempt` label.
- Reuse requires: matching name, owner/purpose/profile labels, expected image reference and image ID, `127.0.0.1:8899` port mapping (exactly one real binding, explicit loopback address, no extra published ports), running state, matching configuration fingerprint, HTTP readiness, and the three model aliases. `NetworkSettings.Ports` entries whose value is `null` are treated as declared-but-unpublished ports, not extra host bindings.
- Startup: renders the Messages profile into the product runtime directory, checks the local image (never pulls), checks the port, runs `docker run --pull=never` with a unique attempt label, requires the full container ID from `docker run`, waits up to 90 seconds for `/v1/models` and the three aliases, then re-inspects by container ID. On failure, timeout, or Ctrl+C, cleanup is attempt-bound and never deletes by container name. A `docker run` timeout performs a bounded recheck for a late-created attempt container. Cleanup results distinguish `removed`, `not found`, `failed`, and `unconfirmed`; query failures, identity mismatches, multiple candidates, and Docker unavailability leave containers untouched and preserve the original startup error and exit code.
- A running container is never replaced automatically. If the configuration changed, the launcher refuses with a `sr stop` hint; if the port is taken by another service (for example the manual OpenAI-profile `step-router` container), it explains how to stop it.
- A second terminal reuses a compatible running container without needing `STEP_PLAN_API_KEY` in its environment. For an already validated local HTTP Mock endpoint only, fingerprint comparison may render the same non-sensitive configuration with the key absent; it never injects `validation-only`. New containers still require a key, real credentials are still rejected for HTTP Mock upstreams, and arbitrary remote HTTP endpoints remain invalid. This was also verified with the official image and local Mock: the second terminal had no Step Plan key while the existing compatible Router retained its original synthetic upstream credential.
- The container is not stopped when a Step Code session exits. `sr stop` validates name, labels, image, full container ID, and port mapping before stopping and removing it; unrelated containers are never touched. In custom-endpoint mode (`STEP_ROUTER_CODE_ENDPOINT`), `sr stop` does not touch any container.
- `sr doctor` is read-only: no container start/stop, no model requests, no configuration writes, no login, no update checks, and no `vllm-sr` host CLI. It distinguishes missing, failed, and unchecked items, reports credential presence without revealing it, and ends with a clear next step.

Advanced/testing override: `STEP_ROUTER_CODE_ENDPOINT` points the launcher at another loopback `/v1` endpoint (for example a local mock or a manually managed local Router). It must be a loopback URL ending in `/v1`; Docker lifecycle checks are skipped and HTTP readiness plus model aliases are verified instead.

## Uninstall and cleanup

Choose only the level you need; do not delete the whole product directory without understanding what it contains:

1. Remove the `sr` command wrappers only: `scripts/install_sr.ps1 -Uninstall` (keeps configuration and sessions).
2. Stop the Router service: `sr stop` (removes only the validated `step-router-messages` container).
3. Remove the product configuration and credential file: `<product root>\.env`, `<product root>\step-code\step-router.config.json`, `config.toml`, `auth.json`, `models-store.json`, `runtime\`.
4. Remove Step Router session history: `<product root>\step-code\agent\sessions\`.

The original `~/.stepcode` directory is never touched by any of these steps.

## Validation status

| Level | Status |
| --- | --- |
| Offline unit and loopback tests (`unittest`, temporary product root, fake CLI, mocked Docker/HTTP, PowerShell 5.1/7 script execution) | Covers configuration rendering, isolated CLI environments, CLI path/argument handling, controlled-mode capability checks, doctor checks, mocked Docker/HTTP, session/model persistence, and wrapper scripts |
| Real Step Code CLI `0.1.3` + local loopback Mock through the production launcher (temporary product home, synthetic HOME with legacy auth fixture, synthetic projects, dummy/no key, simulated upstream response models) | Executed: models, provider, auto/explicit/override restore, colliding project directories, `--session` validation, doctor isolation, tool loop, no legacy credential migration |
| Real Step Code CLI + official Semantic Router v0.5.0 image + local Mock | Passed: real read-tool success, fixed Flash restore after the tool loop, auto restore after switching back, three-layer no-key Router reuse, configuration-mismatch negative control, and confirmed cleanup |
| Real Step Code CLI `0.1.3` + official Semantic Router v0.5.0 image + real Step Plan (non-interactive `--print`, default reasoning effort) | Executed: fixed Step 5 and fixed Flash; Auto → Step 5 and Auto → Flash; real Flash read-tool call with tool-result follow-up; same-session `-c` restore after the tool loop; switch back to Auto; Auto preference restore with cross-model selection; second-terminal no-key reuse of an existing Router; partial Auto tool loops/cross-model continuity (Auto T1 Flash→Step 5 tool loop, Auto T2 restored-session multiple tool calls, Auto T3 restored-session cross-model selection). The real HTTPS upstream body was not directly observed; Router v0.5.0 may surface Step Plan errors as a generic HTTP 400 |
| Lightweight code-reading and README-editing comparisons (fixed Flash, fixed Step 5, Auto; non-interactive `--print`) | Single-run directional evidence only; not a production quality, cost, or latency guarantee |
| Acceptance orchestration (`scripts/acceptance_step_code.py`) | The direct-Mock entry remains historical evidence. The official-image matrix used isolated temporary orchestration around the production `sr` entry, real CLI, pinned image, dynamic Mock, shared deadline, and identity-bound cleanup |
| Interactive TTY session (real terminal UI) | Not executed; only `--print` mode and direct Messages requests were exercised |
| Real daily coding tasks | Broad complex daily coding tasks not executed; only partial lightweight tasks above |
| Long-running stability, cost, latency, and task-success benefits | Not validated; no claim of savings or quality improvement is made |

The local-Mock integration runs with `STEP_PLAN_BASE_URL` pointing at `host.docker.internal:<mock port>` and a `validation-only` dummy key, or directly at the loopback mock through `STEP_ROUTER_CODE_ENDPOINT`. It never contacts Step Plan.

### Official Router acceptance boundaries

The official-image + local Mock run used the production `sr` entry, installed Step Code CLI `0.1.3`, the pinned v0.5.0 image, a dynamic loopback Mock, a temporary product home, and identity-bound cleanup. It did not contact real Step Plan. The separate real Step Plan run used the same production entry, CLI, pinned image, a temporary product home, the real endpoint, non-interactive `--print`, default reasoning effort, and identity-bound cleanup; it did not directly observe real HTTPS request bodies. Partial real non-interactive Auto tool loops and cross-model continuity were exercised (Auto T1/T2/T3), but arbitrary tools or arbitrary cross-model histories remain unverified. Auto and fixed Step 5 use adaptive thinking while fixed Flash keeps its default budget-based thinking request shape; no automatic reasoning-effort scheduling is implemented.

The no-key cases prove that a second terminal without `STEP_PLAN_API_KEY` can reuse an already running compatible Router that retained the first terminal's upstream credential (synthetic in the Mock run, real in the Step Plan run). They do not claim that Router needs no upstream credential.
