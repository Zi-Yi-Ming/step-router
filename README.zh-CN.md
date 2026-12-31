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

## 研究与评测
仓库还包含离线缓存实验和合成语义路由评测。它们是研究工具，不是生产保证。

- [Kai、Vela 与 Pico 三模型对照](docs/decision-model-comparison.md)：最新评测报告。
- [语义路由评测](docs/semantic-routing-evaluation.md)。
- [缓存实验协议](docs/experiment.md)。
- [一步前瞻设计](docs/lookahead.md)。
- [架构说明](docs/architecture.md)。

Kai、Vela 和 Pico 是实验候选模型，不是默认在线路由策略。历史 Native E2E 延迟数据在适用处标记为 `unverified`。仓库不宣称已经确认真实 API 费用下降、Coding Agent 成功率提升或缓存收益。

## 文档
- [运行环境与凭据配置](docs/runtime.md)。
- [原生路由规则、响应头和示例](docs/native-routing.md)。
- [贡献指南](CONTRIBUTING.md)。

## 验证状态
`openai` 与 `messages` 两套 profile 均已通过官方 vLLM Semantic Router v0.5.0 镜像与本地 Mock 上游的集成验收。

- Messages 覆盖动态路由、两个显式别名、JSON/SSE、工具错误历史、会话标识和鉴权传播。
- OpenAI 原有 53 个路由用例及 connectivity、工具循环、流式回归均通过。
- A–G cache mock 属于独立的进程内验证，不经过 Router 或 Mock HTTP 服务。

当前产品版本尚未验证真实 Step Plan、真实 Step Code CLI 和 resume 稳定性。历史 Phase 5D-1C 结果仍作为独立既有证据保留。

## 限制
- 独立产品，不是 StepFun 官方服务。
- 未实现缓存感知的在线路由或自动 reasoning-effort 调度。
- 合成评测标签不衡量真实回答质量、任务成功率、费用节省或缓存收益。
