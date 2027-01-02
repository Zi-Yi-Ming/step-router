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

## Candidate policy: lightweight development routing

This is an opt-in candidate policy for evaluation only. The production default remains the baseline `native-routing` recipe above; `sr`, `router start`, and `router validate` do not select the candidate policy and their configuration fingerprint and container reuse behavior are unchanged.

The candidate is a small overlay in `config/policies/lightweight-dev.yaml` applied by `render_config(..., policy="lightweight-dev")` (and by `scripts/integration_mock.py --policy lightweight-dev`). The baseline `config/router.yaml` stays the single source of truth for models, entrypoints, providers, priorities, and existing protections; the overlay only extends the `native-routing` recipe. When the candidate is rendered, its decision and signal names are part of the rendered configuration, so the rendered-config SHA-256 identity (used by the launcher's reuse check if a future entry point selects a policy) differs from the baseline.

Priority order under the candidate:

| Priority | Decision | Trigger | Model |
| ---: | --- | --- | --- |
| 400 | `step5-complex` | Baseline complex keywords plus candidate conflict/action terms (compatibility, regression, fix/repair, test failures, security, performance, design, install, migrate, scripts/workflows, review the/review this…, risk/risks, delete/remove the file, write it back/write back, execute/run the command, edit the, update the, 修复/兼容/修改/为什么/测试/分析/优化/安全/设计/改成/评估/对比/评审/风险/删除/写回/原有行为/行为变化/运行测试 etc.) | Step 5 |
| 350 | `step5-long-history` | Unchanged: long context plus explicit continuation language | Step 5 |
| 320 | `step5-tool-loop` | Unchanged: active tool loop | Step 5 |
| 311 | `step5-long-context-flash` | Long context (≥16K) plus baseline `flash-simple` | Step 5 |
| 310 | `step5-long-context-dev` | Long context plus `dev-provided` + `dev-light-task` + `dev-guard` | Step 5 |
| 300 | `step5-history` | Unchanged: short continuation/retry language | Step 5 |
| 200 | `flash-simple` | Unchanged: baseline narrow text operations | Flash |
| 150 | `flash-dev-light` | `dev-provided` AND `dev-light-task` AND `dev-guard` | Flash |
| 100 | `step5-default` | No rule matched | Step 5 |

Candidate keyword signals:

- `dev-provided` (OR): the request states that the needed input is inline or self-contained (for example 下面这段/以下/已给出/已提供/贴出/自包含, below/provided/given/following notes/following short function/following code/following function/this snippet/this short function). Weak phrases such as 现有配置/已有配置/现有日志/已有日志/`the following` are deliberately not treated as proof that input is provided, because they also appear in requests that must read or edit an external file.
- `dev-light-task` (OR): a lightweight text or development-artifact operation (解释/总结/整理/列出/转换/润色/翻译/起草/提交说明/更新日志/PR 描述/issue 描述; explain/summarize/rewrite/list/convert/polish/draft/commit message/changelog/PR description/issue description).
- `dev-guard` (NOR): matches only when no conflict, code-action, complexity, tool, history, or explicit file-operation term is present (fix, refactor, review, regression, compatibility, test failures, why, design, implement, script, install, modify, delete, risk, write it back, file lists; 修复/重构/审查/评审/兼容/回归/测试/为什么/分析/实现/修改/继续/脚本/安装/删除/写回/风险 etc.). It also blocks explicit file-operation phrases: 写入/保存到/保存至/编辑/更新文件/更新 readme/读取项目/读取文件; save it to/save to/write to; edit readme/config/settings/file; update readme/config/settings/file; read the following/read the following file/read file/read the file/read config.

`flash-dev-light` therefore requires a provided-input marker, a lightweight operation, and the absence of every guard term. Because the extended `step5-complex` signal has priority 400, explicit review/risk, deletion, write-back, code-update, command, test-running, or file write/save-to-path/edit/update/external-read intent also overrides the baseline `flash-simple` rule (priority 200), not only the new `flash-dev-light` rule. `step5-long-context-flash` and `step5-long-context-dev` deliberately raise the floor for long requests that contain light keywords, so a long code or log excerpt is not downgraded by a short keyword hit. Explicit `step-5-explicit`, `step-3.7-flash-explicit`, legacy aliases, active tool loops, and history continuations keep their existing behavior. Declaring tools alone does not force Step 5. The candidate does not change thinking defaults, `reasoning_effort`, `budget_tokens`, `max_tokens`, provider compatibility settings, or `debug: any`.

Known limitations of the candidate (native signals only, no Python classifier):

- Negation is not understood. Phrases such as “不要修改任何文件” or “不需要重构” match the guard/complex keywords and conservatively stay on Step 5.
- Keyword signals read the current user message, including pasted code, diffs, or logs. A pasted diff that contains 修复/fix is conservatively routed to Step 5 even when the task is drafting a commit message.
- Mixed intent is protected for explicit operation/review vocabulary, but arbitrary natural-language combinations are not fully understood. Explaining an example that merely contains words such as delete/删除 may conservatively fall back to Step 5; there is no semantic negation or intent classification.
- The Router rejects two request shapes before routing with HTTP 400: an assistant message with unanswered `tool_calls` and a message with empty content. The candidate fixture therefore does not include them; the “assistant started a read” state is covered by histories where the tool call is followed by a tool result.
- File operations are recognized only through a bounded set of native keyword phrases, not regex or natural-language understanding. Common write/save/edit/update targets (config, settings, README, file) and explicit read-file phrases are protected; arbitrary file names or indirect wording may fall back to the Step 5 default or rely on other signals. External-read tasks are never treated as provided-input tasks merely because they mention 现有配置/已有日志/`the following`.
- B2 read-only tasks that require the CLI to open a file are not targeted for Flash: explicit external-read phrases stay on Step 5, and a Flash first-turn tool call still enters `step5-tool-loop`.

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
python scripts/integration_mock.py --profile openai --policy lightweight-dev
python scripts/integration_mock.py --profile messages --policy lightweight-dev
```

The Docker integration uses the official v0.5.0 image, a local mock Step Plan backend, a unique container name, an owner label, dynamic ports, and temporary directories. It passes `--pull=never` to `docker run` and checks both response headers and the final request received by the mock backend. Both profiles run the baseline integration and the dev matrix: OpenAI covers connectivity, the original 53 routing cases, tool loop, streaming regressions, and the dev matrix; Messages covers dynamic routing, both explicit aliases, JSON/SSE, tool-error history, session affinity, authentication propagation, and the dev matrix, while skipping OpenAI-only legacy checks (connectivity, the old 53 routing cases, tool loop, and streaming checks) whose report fields stay `null`. The OpenAI A–G cache regression is a separate Python in-process mock run (28 requests); it does not traverse the Router container or Mock HTTP server and is not real Step Plan evidence.

The dev matrix runs the original synthetic fixture `tests/fixtures/lightweight_dev_routing_cases.json` (62 cases: 54 designed plus 8 held-out), the R1 regression fixture `tests/fixtures/lightweight_dev_r1_cases.json` (26 cases: review/risk and delete/modify/write-back/run-test mixed-intent counterexamples, lightweight positive controls, and assistant-text/tool_use conversion cases), and the R5 regression fixture `tests/fixtures/lightweight_dev_r5_cases.json` (12 cases: six file-write/save-to-path/edit/update and external-read counterexamples, two adjacent lightweight positives, and four declared-`read_file` variants). Together the dev matrix has 100 cases, reported separately as `original`, `r1`, and `r5` groups. Each case records baseline and candidate expectations, whether Flash is allowed, whether Step 5 is mandatory, whether input is provided, whether tools are expected, and a rationale. The matrix covers provided-input text tasks, B1 config/code queries, B2 read tasks (kept on Step 5; `dev_b2_read` keeps `must_step5=false` and `allow_flash=false`), local edits, explicit file operations, complex engineering, paired Chinese/English conflict cases, negation, history, long context, tool-loop variants, mixed language, explicit/legacy aliases, uncertain requests, held-out natural expressions, and R1/R5 regression cases. Its static fixture derivation is not a substitute for real Router results.

### Candidate validation status

R1–R2 (historical harness evolution): R1 passed 889 → 893 offline tests; Messages Baseline passed the six base checks but stopped at case 17 on the old response-model/stop_reason assertion, and Candidate was not run. R2 passed 916 offline tests; Messages Baseline reached 43 PASS, 1 FAIL (`tool-loop-parallel`), 44 NOT_RUN with 50 accepted Mock POSTs of the 94 hard limit, showing that Router v0.5.0 splits each `tool_result` block into its own user message; the strict transit contract was not relaxed and Candidate was not run after the stop rule. The R2 executed portion (44 cases) was 40 Step 5 / 4 Flash, with 2 `must_step5` wrong Flash downgrades (`complex-review-pr-en`, `neg-summary-compat-zh`).

R3 (historical, official v0.5.0 image + local Mock, pre-R5 overlay):

- Offline gate: 940 tests collected and passed; the strict Messages transit contract was also checked with a 176-run simulated-router walk (88 cases × 2 policies).
- Baseline Messages passed the six base checks and 88/88 dev-matrix cases using 94 accepted Mock POSTs (0 rejected; hard limit 94; 3 Step 5 / 3 Flash base plus 68 Step 5 / 20 Flash matrix). Candidate Messages passed the six base checks and 88/88 dev-matrix cases with 94 accepted Mock POSTs (3 Step 5 / 3 Flash base plus 53 Step 5 / 35 Flash matrix). Split-history cases 44, 45, and 88 passed only with the strict semantic-equivalence form: each `tool_result` becomes its own single-block user message in order with matching assistant `tool_use` IDs and unchanged content/`is_error`, and optional trailing text becomes following user message(s).
- Paired 88×2 independent recompute: every case matched its static fixture expectation under both policies; transitions were Step 5→Step 5 40, Step 5→Flash 28, Flash→Step 5 13, Flash→Flash 7; Auto Flash was 19/85 → 34/85; `must_step5` wrong downgrades were 11/41 → 0/41; all 8 tool-history continuations stayed on Step 5; tools-declared cases materialized `tool_choice={"type":"auto"}` when omitted, with 3 `tool_use` terminals (`b2-read-config-zh`, `b2-read-readme-en`, `tools-declared-dev-light`) and 8 text follow-ups.
- These R3 numbers belong to the R3 overlay version. They must not be presented as R5 results after the R5 overlay protection changes.

R4 (bounded live Step Plan comparison with Step Code CLI, official Router v0.5.0 and six tool-history replays)

- Final offline regression: 956 tests passed.
- Real phase: 18 units and 22 POSTs. Fourteen CLI launches produced 16 real CLI model POSTs; six additional POSTs were P44/P45/P88 protocol replay under both policies. Both arms used the `step-router` Auto alias; the difference was Baseline versus Candidate policy, not a fixed explicit Step 5 alias comparison.
- CLI-only metrics: Step 5 requests 8 → 4, Step 5 tokens 13,154 → 8,288, total tokens 13,154 → 14,587, and L1–L4 cumulative CLI wait 10.687s → 13.439s (+25.75%). Baseline used Step 5 for all four light tasks. Candidate used Flash for all four, with no tool calls. The automatic checks passed 2/4 for Baseline and 3/4 for Candidate. A separate post-hoc, non-blind review found all four answers acceptable under each policy. H1/H2 stayed on Step 5 under both policies, including a successful read and same-session restore. P44/P45/P88 checked protocol acceptance and response completion and are excluded from the CLI task metrics.
- R4 evidence boundaries: `a1-a2-prefix-repro.json` is post-fix evidence and cannot serve as pre-fix original failure evidence; the first real preflight triggered `GLOBAL_STOP` on container identity with 0 real requests, after which the same Baseline container was reused; the historical `freeze_document` omitted `r4_units.py`; the automated cleanup summary was false because of same-prefix misidentification, and the final independent check confirmed both full container IDs were absent.
- R4 does not establish universal speedup, cost/quota savings, or overall coding quality improvement. The R5 protection rules have not been rerun against real Step Plan.

R5 (current overlay and fixture; offline + four official-image Mock combinations):

- Offline regression (989 tests, 0 failures/errors/skips) and static fixture derivation cover all 100 cases (original 62, R1 26, R5 12) under both policies; the R5 fixture adds file-write/save-to-path/edit/update and external-read counterexamples, adjacent positives, and declared-`read_file` variants, and keeps B2 label semantics (`must_step5=false`, `allow_flash=false`) while reporting external-read downgrades separately.
- Official v0.5.0 image + local Mock acceptance (R5.1) passed all four combinations (Messages/OpenAI × Baseline/Candidate) with the production `integration_mock.py`. Each Messages run used 106 accepted Mock POSTs (6 base + 100 matrix, 0 rejected, hard limit 106); each OpenAI run used 162 Mock POSTs (4 connectivity + 53 legacy routing cases + 2 tool loop + 3 stream checks + 100 matrix) plus 28 separate in-process cache mock requests. All four runs completed 100/100 dev-matrix cases and cleaned up their container and Mock process. Actual Step 5 / Flash counts were Baseline 79/21 and Candidate 63/37 in both protocols; transitions were Step 5→Step 5 49, Step 5→Flash 30, Flash→Step 5 14, Flash→Flash 7; `must_step5` wrong Flash downgrades were 12 → 0; `allow_flash` Flash 9 → 37; held-out Flash 3 → 6; B2 external-read cases stayed Step 5 (6/6) under both policies; tools-declared cases were Baseline 15 Step 5 and Candidate 14 Step 5 / 1 Flash; explicit/legacy aliases stayed 2 Step 5 / 1 Flash. Messages and OpenAI selected models/decisions matched on all 100 cases for both policies.
- R5 special cases: case 40 (`tools-declared-dev-light`) was Baseline Step 5 / Candidate Flash under both protocols and returned a `read_file` tool call; the production runner validated the declared name, schema, and contract arguments (`{"path":"mock/note.txt"}`), though the literal argument value is not persisted in the report (the report stores terminal kind/transit status and offline tests verify the Mock builder output). Messages cases 44/45/88 passed only with the strict semantic-equivalence split rule under both policies (`strict_shape_equal=false`, `equivalent_after_tool_result_split=true`): 44 split two tool results into two user messages; 45 split one tool result plus one trailing user message; 88 split two tool results plus one trailing user message. All 12 R5 cases matched their frozen expectations under both protocols and policies; no real Step Plan request was sent.
- R5.1 B0 preflight corrected the tri-state query semantics: a failed Docker query (daemon unavailable, timeout, permission, non-zero rc, incomplete output) is `UNVERIFIED` with `null` for the affected boolean, never “clean”; gate release requires every required Docker/image/container/resource check to be explicitly true. The earlier R5 daemon-unavailable preflight remains historical evidence and was not used as acceptance evidence.

### Evidence boundaries

Three different kinds of evidence are kept separate and must not be substituted for one another:

1. **Offline tests and simulated-router walks**: unit tests and local simulations (including a test double of the v0.5.0 Messages codec that splits each `tool_result` into its own user message, runs the real local Mock response builder, and drives the production case runner) verify harness logic and regression behavior without Docker or the official Router. They cannot prove what the real Router selects.
2. **Official v0.5.0 image + local Mock upstream**: proves container startup, configuration rendering, routing headers/selected model, protocol/transport validation, request accounting, and Mock backend behavior for the checked cases. It sends no real Step Plan request and does not measure real-model quality, cost, or latency.
3. **Real Step Plan validation through the production `sr` launcher**: R4 bounded paired validation (22 POSTs, 14 CLI launches, P44/P45/P88 protocol replay) plus historical prior evidence (non-interactive fixed Step 5/Flash, Auto → Step 5/Flash, real Flash read-tool call with tool-result follow-up, same-session `-c` restore, Auto preference restore, second-terminal no-key reuse, and partial Auto tool loops/cross-model continuity: Auto T1 Flash→Step 5 tool loop, Auto T2 restored-session multiple tool calls, Auto T3 restored-session cross-model selection). It was not rerun in the R1/R2/R3/R5 Mock sessions; the real HTTPS upstream request body was not directly observed, and Router v0.5.0 may surface Step Plan errors as a generic HTTP 400. Historical Phase 5D-1C results remain separate prior evidence.

The Messages profile's six base integration checks and the 88-case dev matrix passed official-image integration with a local Mock upstream under both policies in R3; in R5.1 the Messages 100-case dev matrix passed under both policies, and the OpenAI 100-case dev matrix plus connectivity, 53 legacy routing cases, tool loop, and stream checks passed under both policies. Session-affinity preservation within the checked tool loop is not task-level Hold. Auto and fixed Step 5 use adaptive thinking; fixed Flash keeps its default budget-based thinking request shape; no automatic effort scheduling is implemented.

## Not yet validated

- interactive TTY Coding Agent sessions;
- long-running stability and broad complex real engineering tasks;
- arbitrary tool coverage or arbitrary cross-model history continuity beyond the checked Auto T1/T2/T3 cases;
- routing quality or task success across a large representative task suite; R4 is a single bounded run with 6 tasks and non-blind semantic review, not a statistical quality study;
- automatic quality scoring for R4 light tasks (mechanical false negatives were resolved only by a separate non-blind semantic review);
- cache-aware online routing;
- automatic reasoning-effort scheduling;
- automatic `xhigh` / `max` safety on Flash;
- compaction continuity and full session affinity;
- the R5 protection rules against real Step Plan (only offline tests and official-image local Mock acceptance cover them);
- Step Code Desktop and any desktop provider/configuration integration;
- Step Code CLI `@file` / `--no-tools` behavior for B2 read tasks.

## Future work

Future work may evaluate a newer pinned Semantic Router version for native effort policies, effort ladders, warm-model tracking, tool-turn decision hold, and compaction continuity. Any upgrade must be opt-in and must preserve the current v0.5.0 experiment entrypoints.
