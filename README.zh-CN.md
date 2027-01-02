# Step Router

[English](README.md) · 简体中文 · [运行说明](docs/runtime.md) · [原生路由](docs/native-routing.md)

面向 Coding Agent 与日常开发的轻量 Step Plan 路由，由官方 vLLM Semantic Router 驱动。

Step Router 提供默认的 OpenAI Chat Completions 或可选的 Anthropic Messages 原生入口，并由上游 vLLM Semantic Router 在 Step 5 与 Step 3.7 Flash 之间选模。在线路径使用确定性的 Keyword、Conversation 和 Context 规则；Python 不代理实时请求，也不参与选模。仓库保留离线研究工具，但它们不属于在线选模路径。

本项目不是 StepFun 官方服务，与 StepFun 的托管产品没有隶属关系。

## 功能
- 面向 `127.0.0.1:8899` 的 OpenAI 兼容 Chat Completions 入口。
- 为 Step Code 提供可选的 `/v1/messages` 原生 Anthropic Messages 入口。
- 通过 vLLM Semantic Router v0.5.0 进行自动规则路由。
- 支持显式指定 Step 5 或 Step 3.7 Flash，并提供离线研究工具。
- `sr` 启动器：在任意项目目录通过 Step Router 运行原生 Step Code CLI，独立配置、自动启动 Router，并支持会话恢复。

## 快速开始
使用 Python 3.12。启动路由器时，需要运行 Docker Desktop 或 Docker Engine。

```bash
git clone https://github.com/Zi-Yi-Ming/step-router.git
cd step-router
python -m pip install -r requirements.txt
```

离线 demo 只依赖 Python 标准库。路由器配置校验和启动需要 PyYAML。

| 命令 | 额外依赖 |
| --- | --- |
| `python -m step_router demo` | 无；离线运行 |
| `python -m step_router router start` | Docker 与 `STEP_PLAN_API_KEY` |
| `python -m step_router router start --profile messages` | Docker 与 `STEP_PLAN_API_KEY` |
| `python -m step_router router status` | Docker |

可选的离线配置校验与启动步骤分开：

```bash
python -m step_router router validate
```

`router validate` 需要宿主机安装 `vllm-sr` 0.5.0 CLI，可在 `PATH`、仓库本地虚拟环境或 `VLLM_SR_BIN` 指定的位置找到。它不是 `router start` 的前置条件；`router start` 直接使用官方 Docker 镜像，不要求该 CLI。

在 Bash 中配置 Step Plan API Key：

```bash
export STEP_PLAN_API_KEY="your-step-plan-key"
```

也可以从 PowerShell 通过隐藏输入创建或更新被 Git 忽略的本地 `.env` 文件：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/init_credentials.ps1
```

进程环境变量优先于 `.env`。不要提交 API Key 或真实请求日志。

在仓库根目录的 Bash 或 PowerShell 中启动并查看路由器：

```bash
python -m step_router router start
python -m step_router router status
```

`start` 成功只表示容器已创建，不代表服务已经就绪。`status` 只报告容器状态。检查本地 HTTP 就绪状态：

```bash
curl -fsS http://127.0.0.1:8899/v1/models
```

```powershell
Invoke-RestMethod http://127.0.0.1:8899/v1/models
```

返回的模型列表应包含 `step-router`。如果容器刚启动，请稍等后重试。该检查只证明本地 HTTP 服务和入口已可访问，不能证明上游 API Key 有效或真实模型请求会成功。

## 协议 profile

默认 `openai` 保持现有 Chat Completions 行为；`messages` 可选择启用同一 loopback 端口上的原生 Anthropic Messages。一个运行中的 Router 实例只提供一个 profile，切换前请先停止实例。

```bash
python -m step_router router validate --profile openai
python -m step_router router validate --profile messages
python -m step_router router start --profile messages
```

`start` 与 `validate` 使用相同的 profile 选择和渲染代码，并会拒绝非法 profile。`STEP_PLAN_PROTOCOL` 仍只表示 HTTP/HTTPS scheme，不表示 API format。

为 Step Code 手动配置 Anthropic 兼容提供方：

```text
Base URL: http://127.0.0.1:8899/v1
Model: step-router
```

自动路由使用 `step-router`，固定 Step 5 使用 `step-5-explicit`，固定 Flash 使用 `step-3.7-flash-explicit`。Step Code 会追加 `/messages`；上游 base 必须保留 `https://api.stepfun.com/step_plan/v1`，最终路径才是 `/step_plan/v1/messages`。Step Router 不会修改 Step Code 的全局配置。

Messages profile 与 OpenAI 共用 entrypoints、recipes、原生信号、优先级、保守的工具循环升级策略和显式别名。它不引入 Decision Model、缓存感知切换、Hold 策略或 Python 推理代理。同一个运行实例不能同时为两种协议提供不同的原生 backend profile。

## Step Code 启动器（`sr`）

`sr` 在任意项目目录启动原生 Step Code CLI，并通过 Messages profile 的 Router 路由模型。前提：Python 3.12、已安装 Step Code CLI（`step`）、运行中的 Docker daemon 且本地已有官方 Router 镜像、以及 Step Plan API Key。

一次性配置（PowerShell）：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/init_sr_credentials.ps1
powershell -ExecutionPolicy Bypass -File scripts/install_sr.ps1
# 按提示自行把输出目录加入 PATH，然后打开新的终端
```

`init_sr_credentials.ps1` 支持可选的 `-ProductHome <dir>`（否则依次使用 `STEP_ROUTER_HOME`、`%LOCALAPPDATA%\StepRouter`），以原子方式写入 `.env`，保留无关配置行和原有换行符，兼容 Windows PowerShell 5.1 与 PowerShell 7。`install_sr.ps1` 会拒绝覆盖无关的 `sr` 命令或非本工具生成的文件，并且不会修改 PATH 或 PowerShell Profile。

日常使用（任意项目目录）：

```text
sr                       # 新会话，默认自动路由
sr --model auto          # 显式自动路由
sr --model step5         # 固定 Step 5
sr --model flash         # 固定 Step 3.7 Flash
sr -c                    # 恢复当前项目最近一次 Router 会话
sr -r                    # 打开原生 Step Code 会话选择器
sr --session <id>        # 恢复指定的 Router 会话（完整 ID 或唯一前缀）
sr -c --model step5      # 恢复并切换模型
sr doctor                # 只读诊断，不发送模型请求
sr stop                  # 停止由 sr 管理的 Router 容器
```

`-c` 与 `--session <id>` 会恢复会话保存的路由模型（auto 保持 auto；固定的 Step 5/Flash 选择会保留，包括恢复时显式切换的 `sr -c --model flash` 等）。`--session` 只接受当前项目的会话 ID 或唯一前缀，不接受文件路径。`-r` 打开原生选择器，恢复历史；未指定 `--model` 时使用自动路由。

原始 `step` 命令保留自己的账户、配置、模型与历史。`sr` 使用 `%LOCALAPPDATA%\StepRouter`（可用 `STEP_ROUTER_HOME` 覆盖）下的独立命名空间：独立 provider `step-router-local`、独立 `auth.json`、以及按项目隔离的原生会话目录（`p-<hash>`，避免 `foo-bar` 与 `foo\bar` 之类的路径撞名）。所有 CLI 子进程（正常启动、`doctor` 版本探针、模型发现）都由同一套隔离环境构造，移除继承的 `STEP_*`/`STEPCODE_*` 变量；`sr` 不会读取或复制 `~/.stepcode/auth.json`，不会写入 `~/.stepcode`，也不会把当前项目的 `.env` 当作 Router 凭据。原版 Step Code 的用户级 MCP、Skills、扩展和历史会话不会自动继承。`sr` 会关闭原生多智能体 workflow 能力（`STEP_DISABLE_WORKFLOW=1`），因为其附加的 system reminder 会遮挡用户请求，使 Router 的关键词信号无法命中；原始 `step` 不受影响。

Router 容器（`step-router-messages`）在多个终端和项目间共享，按需自动启动，不会自动拉取镜像，会话退出后保持运行。每次启动带有随机 attempt 标签，失败清理只按完整容器 ID + 该标签删除本次创建的实例；`sr stop` 只会在名称、标签、镜像、完整容器 ID 和显式 `127.0.0.1` 端口映射全部校验通过后删除容器。配置目录、生命周期、清理层级与兼容细节见 [Step Code 启动器](docs/step-code.md)。

## 客户端接入
```text
Base URL: http://127.0.0.1:8899/v1
Model: step-router
```

使用 `step-router` 自动路由，使用 `step-5-explicit` 固定 Step 5，或使用 `step-3.7-flash-explicit` 固定 Flash。历史静态别名见[原生路由说明](docs/native-routing.md)。

自动入口 `step-router` 支持 `reasoning_effort` 取值 `low`、`medium` 和 `high`。`xhigh` 或 `max` 请使用 `step-5-explicit`；路由器会原样透传，不会自动截断。

以下请求会调用配置的 Step Plan 后端，并消耗真实 Step Plan 额度。

```bash
curl http://127.0.0.1:8899/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"step-router","messages":[{"role":"user","content":"Translate this sentence into English: 今天天气很好。"}],"stream":false}'
```

完成客户端请求后，停止并删除容器：

```bash
python -m step_router router stop
```

## 路由行为
| 请求特征 | 选中模型 |
| --- | --- |
| 复杂编程、重构、代码审查或多步骤规划 | Step 5 |
| 依赖历史的续写或活跃工具循环 | Step 5 |
| 窄范围翻译、提取、格式化、改写或摘要 | Step 3.7 Flash |
| 未命中规则 | Step 5 |

vLLM Semantic Router 在转发请求前完成在线选模。复杂规则优先于简单规则。这是可解释的确定性规则，不是训练得到的语义分类器。

### 实验性候选策略

生产默认策略仍是 Baseline `native-routing` recipe。实验性候选 overlay（`config/policies/lightweight-dev.yaml`）目前只通过 `render_config(..., policy="lightweight-dev")` 和 `scripts/integration_mock.py --policy lightweight-dev` 显式启用评测；`sr`、`router start` 与 `router validate` 仍使用 Baseline，现有公开模型 ID 与别名语义不变。

在合成开发用例和官方镜像 + 本地 Mock 验收中，候选策略通过关键词规则把起草提交说明、列出输入中已有的配置默认值等轻量任务交给 Flash。复杂任务、长上下文、带对话历史的请求、活跃工具循环和明确的文件操作仍交给 Step 5。显式指定模型时保持用户的选择。在一次小规模真实 Step Plan 对照（R4）中，候选策略减少了 Step 5 的请求数和 token 用量，但 CLI 的总 token 用量上升，四个轻任务的累计等待时间增加了 25.75%。这次对照尚不足以证明延迟、费用、额度消耗或任务质量有稳定改善。详见[原生路由说明](docs/native-routing.md)。

## 研究与评测
仓库还包含离线缓存实验和合成语义路由评测。它们是研究工具，不是生产保证。

- [Kai、Vela 与 Pico 三模型对照](docs/decision-model-comparison.md)：最新评测报告。
- [语义路由评测](docs/semantic-routing-evaluation.md)。
- [缓存实验协议](docs/experiment.md)。
- [一步前瞻设计](docs/lookahead.md)。
- [架构说明](docs/architecture.md)。

Kai、Vela 和 Pico 是实验候选模型，不是默认在线路由策略。历史 Native E2E 延迟数据在适用处标记为 `unverified`。仓库不宣称已经确认真实 API 费用下降、Coding Agent 成功率提升或缓存收益。

## 文档
- [Step Code 启动器（`sr`）](docs/step-code.md)。
- [运行环境与凭据配置](docs/runtime.md)。
- [原生路由规则、响应头和示例](docs/native-routing.md)。
- [贡献指南](CONTRIBUTING.md)。

## 验证状态
`openai` 与 `messages` 两套 profile 均已通过官方 vLLM Semantic Router v0.5.0 镜像与本地 Mock 上游的集成验收。

- Messages 覆盖动态路由、两个显式别名、JSON/SSE、工具错误历史、会话标识和鉴权传播。
- OpenAI 原有 53 个路由用例及 connectivity、工具循环、流式回归均通过。
- R5.1 使用官方镜像和本地 Mock 验收两套协议。每套协议在 `baseline` 和 `lightweight-dev` 两种策略下均通过全部 100 条开发用例（原有 62 条、R1 新增 26 条、R5 新增 12 条）。Messages 每组由 Mock 接受 106 次 POST 请求，拒绝 0 次。OpenAI 每组记录到 162 次 HTTP POST 请求，与预期一致。四组均未调用真实 Step Plan。
- A–G cache mock 属于独立的进程内验证，不经过 Router 或 Mock HTTP 服务。

Step Code 启动器（`sr`）的验证层次：

- 离线单元与 loopback 测试覆盖配置渲染、隔离 CLI 环境、CLI 路径与参数处理、受控模式能力检查、doctor 检查、Mock Docker/HTTP、会话/模型持久化以及 PowerShell 包装脚本。
- 真实 Step Code CLI `0.1.3` + 本地 Mock（经生产启动器）覆盖模型/provider 映射、自动/覆盖后的模型持久化、撞名项目隔离、`--session` 校验、doctor 隔离、工具循环，以及不迁移原版凭据。
- 真实 Step Code CLI + 官方 Router 镜像 + 本地 Mock 验证了 read 工具成功执行、工具循环后的固定 Flash 恢复、切回 Auto 后的会话恢复、无 Key 复用已有 Router、配置不匹配负对照及清理确认。
- 真实 Step Code CLI `0.1.3` + 官方 Semantic Router v0.5.0 + 真实 Step Plan（非交互式 `--print`、默认推理强度）覆盖固定 Step 5 与固定 Flash、Auto → Step 5 与 Auto → Flash、真实 Flash read 工具调用及工具结果回传、工具循环后的同会话 `-c` 恢复、切回 Auto、Auto 偏好下的跨模型恢复，以及第二终端无 Key 复用已有 Router。另已完成部分真实非交互式 Auto 工具循环与跨模型连续性验证：Auto T1 经 `flash-simple` → Flash read → `step5-tool-loop` → Step 5 后续处理；Auto T2 恢复同一会话完成多次工具调用与工具循环后续请求；Auto T3 恢复会话后保持 Auto 路由、在上一轮 Step 5 之后切换到 Flash，并在无 Key 的第二终端复用已有 Router。这些结果不代表任意工具或任意跨模型历史均已覆盖。真实 HTTPS 上游请求正文未直接观测，Router v0.5.0 仍会把部分 Step Plan 错误表现为通用 HTTP 400。
- 固定 Flash、固定 Step 5 与 Auto 在轻量代码阅读和 README 编辑任务上的单次对比仅作方向性证据，不构成生产性能、成本或质量承诺。

当前版本尚未验证：交互式 TTY 会话、长期稳定性、广泛的复杂真实工程任务、任意工具/跨模型历史连续性、自动推理强度调度、缓存感知动态路由收益，以及成本、延迟或任务成功率收益。历史 Phase 5D-1C 结果仍作为独立既有证据保留。

## 限制
- 独立产品，不是 StepFun 官方服务。
- Auto 与固定 Step 5 使用 adaptive thinking；固定 Flash 保持默认的 budget-based thinking 请求形态。`xhigh`/`max` 扩展映射仅由固定 Step 5 声明。未实现自动 reasoning-effort 调度或缓存感知的在线路由。
- 合成评测标签不衡量真实回答质量、任务成功率、费用节省或缓存收益。
- `sr` 关闭 Step Code 的多智能体 workflow 能力，且不继承原版 `~/.stepcode` 的 MCP、Skills、扩展或会话。普通模式仍会发现共享 `.agents`/`.claude` Skills 与项目上下文文件；`STEP_ROUTER_CONTROLLED_ENV=1` 会禁用这些来源，且启动器与 `sr doctor` 都会在继续前核验所需 CLI 支持。受控模式会把 CLI 子进程的 `HOME`/`USERPROFILE`/XDG/`APPDATA` 重定向到产品目录，并保留显式 `--extension` 路径；它本身不是文件路径级沙箱，`--tools` 只限制工具名称，不限制路径。
- `sr -r` 可恢复历史，但在未指定 `--model` 时会回落到自动路由，因为原生选择器在启动后才确定会话。
- 同一项目若通过不同路径写法（移动/重命名目录或 junction）访问，会使用新的按项目会话目录。
- 官方 Semantic Router v0.5.0 无法解码部分 Step Plan 错误信封，会把上游错误表现为通用 HTTP 400。
- 真实 Step Plan 验证使用非交互式 `--print` 和默认推理强度；固定 Flash/Step 5 与 Auto → Step 5/Flash 调用、Flash read 工具后续处理，以及部分 Auto 工具循环/跨模型连续性已通过；交互式 TTY 会话、长期稳定性、广泛复杂工程任务和任意工具/跨模型历史仍需单独验证。
- 尚无证据表明路由降低了成本、延迟或提高了任务成功率。
- R5 新增的候选保护规则已通过离线测试与官方 Router 镜像 + 本地 Mock 验证，尚未在真实 Step Plan 上重跑。
