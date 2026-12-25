# Step Router

[English](README.md) · 简体中文 · [运行环境](docs/runtime.md) · [实验方案](docs/experiment.md) · [前瞻策略](docs/lookahead.md) · [贡献指南](CONTRIBUTING.md)

一个编程助手已经用 Step 5 读过几万 token 的代码。下一轮只需要解释一段测试日志。此时切换到 Step 3.7 Flash，节省的输出费用能否抵消重新处理历史的成本？

Step Router 是一个独立研究原型。它可以在本地模拟路由策略，也可以直连 Step Plan 或通过 [vLLM Semantic Router](https://github.com/vllm-project/semantic-router) 的静态入口回放实验。本项目与阶跃星辰的同名服务没有隶属关系。

**研究进度**　A–G 实验策略使用预设难度和历史前缀估计值；原生 `step-router` 使用确定性路由规则。真实 Coding Agent 任务质量和生产收益尚未验证。

## 原生动态路由

Step Router 现已提供基于 vLLM Semantic Router v0.5.0 的原生 `step-router` 入口。Semantic Router 使用 Keyword、Conversation 和 Context 规则，在转发前选择 `step-5` 或 `step-3.7-flash`。Python 不参与在线选模。

前置依赖：Python 3.12、PyYAML（`python -m pip install -r requirements.txt`）、vLLM Semantic Router v0.5.0 CLI（位于 `PATH`、仓库本地虚拟环境，或由 `VLLM_SR_BIN` 指定），以及可用的 Docker daemon。继续前请先阅读[运行说明](docs/runtime.md)。

```bash
export STEP_PLAN_API_KEY=...
python -m step_router router validate
python -m step_router router start
```

OpenAI 兼容客户端配置：

```text
Base URL: http://localhost:8899/v1
Model: step-router
```

需要固定模型时使用 `step-5-explicit` 或 `step-3.7-flash-explicit`。由于 Semantic Router v0.5.0 禁止 entrypoint 与 backend model ID 同名，`step-5` 和 `step-3.7-flash` 保留为 Provider model ID。

自动入口 `step-router` 仅支持客户端 `reasoning_effort` 取值 `low`、`medium` 和 `high`。`xhigh` 或 `max` 请使用 `step-5-explicit`；路由器会原样透传该值，不会自动截断或改写。

当前 baseline 将命中狭窄翻译、提取、格式转换、改写和摘要规则的请求路由到 Flash；命中复杂编程、审查、规划、续写和活跃工具循环规则的请求路由到 Step 5；未命中规则时默认 Step 5。这是可解释的规则路由，不是训练得到的语义分类器。

原生路由目前仅通过 mock 协议和集成测试验证。真实 Step Plan 响应、真实 Coding Agent 会话、缓存感知的在线路由和自动 reasoning-effort 调度尚未验证。

入口、规则、请求示例、响应头、验证方法和限制见[原生动态路由](docs/native-routing.md)。

## 语义路由评测

Phase 4C-1 使用 120 条 synthetic Coding Agent 请求评测 Kai 0.6B，按 40 条 Development / 80 条 Held-out Test 划分。原生实验采用 vLLM Semantic Router v0.5.0 的 `model_runtime` deployment，附着到外部 `vllm-srun 0.2.0` runtime，模型以 CPU FP32 运行，上游为本地 Mock Step Plan backend；没有调用真实 API。

相对当前规则，Kai 将 easy Flash-only 的过度路由从 19/26 降到 3/26，但严格 Step 5-only 降级从 0/22 升至离线 R3 的 5/22、原生语义路由的 4/22。CPU 上语义路径的配对端到端额外延迟 P50 为 348.7 ms、P95 为 449.1 ms，冷启动 31.7 s，峰值工作集约 4.0 GiB。这些 synthetic 结果不能证明真实 Coding Agent 成功率提升或真实 API 费用节省，生产路由也未修改。

实验使用 [config/semantic-routing-evaluation.yaml](config/semantic-routing-evaluation.yaml)，不是生产配置 [config/router.yaml](config/router.yaml)。总体 80 例与 automatic-only 76 例对照、归因、限制和复现边界见[语义路由评测报告](docs/semantic-routing-evaluation.md)。

## 一分钟上手

Python 3.12。演示和决策命令仅使用标准库；运行测试前需安装声明依赖。无需 Key 或 Docker。

```bash
python -m pip install -r requirements.txt
python -m step_router demo
python -m step_router decide --complexity 0.2 --prompt 31000 --step-cached 30000 --output 32
python -m unittest discover -s tests -v
```

打开终端最后打印的 `results/demo-*/report.html`。调节已缓存的前缀和预计输出长度，比较留在 Step 5 和切到冷启动 Flash 的单次开销。演示假设各模型分别保留上轮完整输入，每轮增加 32 个 token。所有延迟留空。

### 一次决策

以上例中的 31,000 个输入 token 为例，假设 Step 5 能复用其中 30,000 个，Flash 无可复用前缀，预期输出 32 个 token。按仓库中的单价计算，Step 5 约为 0.02864 元，Flash 约为 0.04211 元。把预计输出调到 2,048 个 token，再运行一次即可观察选择变化。

`decide` 接收外部难度分数、输入长度、两个模型的可复用前缀估计量和预计输出长度。难度达到 0.7 时优先 Step 5，低于 0.7 时选择下式较小的模型。

```text
估算费用 = ((输入 - 命中) × 未命中价 + 命中 × 命中价 + 输出 × 输出价) / 1,000,000
```

`--flash-cached` 和 `--step-cached` 均默认 0。难度阈值是可替换的初始假设。比较使用 [StepFun 公开 API 单价](https://platform.stepfun.com/docs/zh/guides/pricing/details) 的快照，保存在 `step_router/experiment.py`。它不能预测 Step Plan 实际扣量。

## 导入已有实验记录

将路径替换为自己的 JSONL 文件，即可离线生成报告。

```powershell
python -m step_router report path/to/cache-experiment.jsonl
```

每行应有 group（A–D）、model（真实 ID、静态入口或后端名）、prompt_tokens 和可选的 cached_tokens、completion_tokens、ttft_ms 等。也支持 Chat Completions 的嵌套 usage 对象。例子如下。

```json
{"group":"A","turn":1,"model":"step-5","status":"ok","prompt_tokens":8192,"cached_tokens":0,"completion_tokens":8}
```

每组按四轮顺序提交，轮次从 1 开始，重复实验重新计数。全为 skipped_missing_env 时只提示 PENDING。混合状态、标明 mock 的记录、不完整序列与不支持的字段结构会停止导入。导入文件的来源无法独立验证。真实文件如果采用不同的字段名，请在 `step_router/importer.py` 里补映射，并用脱敏样本添加测试。

## 本地网关

运行 `python -m step_router cache --mock --context-tokens 8192` 可以离线检查实验流程。该 Python Mock 默认覆盖 A–D（单次重复 16 个请求）；使用 `--groups A,B,C,D,E,F,G` 可覆盖全部七组（28 个请求）。Docker 设置使用 vLLM Semantic Router v0.5.0。`step-router` 是新的原生动态入口；原有别名仍为静态入口，`step-router-v2` 仍固定 Step 5。独立的实验引擎在 live 或 mock 的 E/F/G 运行中仍由 Python 选模，但它不属于原生网关数据路径。

请先阅读[运行说明](docs/runtime.md)。配置凭据后，`cache` 需要指定 `--dry-run` 或 `--mock` 才能离线使用，`verify` 需要指定 `--check-only`。

## 可选的真实接入

已有本地采集结果时优先导入。下列命令默认只打印计划。只有显式添加 `--live` 才会发送请求，使用相应的订阅额度。

```bash
python -m step_router smoke --target direct
python -m step_router smoke --target router
python -m step_router probe --target direct --size-k 8
python -m step_router probe --target router --size-k 8 --policies
```

- 直调固定使用 `https://api.stepfun.com/step_plan/v1/chat/completions`。优先读取进程变量 STEP_PLAN_API_KEY，其次是本仓库根目录的 .env，最后可在交互终端隐藏输入。不会写回密钥或自动回退到普通付费 API。
- 本地模式只连接 `http://127.0.0.1:8899/v1/chat/completions`，使用 `stepthesis/step5` 和 `stepthesis/step37-flash` 两个入口。请先启动已配置 Step Plan 的 Router。仅当网关需要单独认证时设置 STEP_ROUTER_API_KEY。上游地址、计费和路由行为由你的网关配置控制，客户端无法替它保证。
- smoke 默认每个端点各请求两个模型，共 4 次。指定单个端点时为 2 次。使用独立的会话 ID 检查流式响应和返回模型。Router 记录可获得的 selected model、decision 和 response path。
- probe 默认向一个端点串行发出 16 次请求。可选 1、8、16、32、64 K 规模，按字符数近似生成。以模型实际返回的 prompt_tokens 为准。输出上限可用 `STEPTHESIS_MAX_TOKENS` 调整。添加 --policies 会扩展为 24 次。每次启动都使用新的运行 ID，重复运行会再次消耗额度。
- 不跟随重定向，不自动重试，首次失败即停止，保留已完成的逐轮记录。禁止提交 .env、原始凭据及真实响应日志。

## 实验设计

下表 A–G 组属于实验 runner：E 使用每轮预设难度，F 增加前缀成本估计，G 增加一步缓存前瞻。它们与原生 `step-router` 相互独立；后者使用确定性 Keyword、Conversation 和 Context 规则，Python 不参与在线选模。

| 组别 | 策略 | 四轮轨迹 |
| --- | --- | --- |
| A | 固定 Step 5 | S S S S |
| B | 固定 Flash | F F F F |
| C | 切出再切回 | S S F S |
| D | 交替切换 | S F S F |
| E | 按预置难度分流 | S F F S |
| F | 难度门槛 + 前缀成本估计 | 每轮选择 |
| G | 难度门槛 + 前缀成本 + 一步缓存前瞻 | 每轮选择 |

各组的首条消息使用独立标识，组内仅追加统一的历史消息。离线演示使用固定回复。在线实验会追加上轮的真实回答，分析组间差异时需考虑回答长度和内容的变化。E 和 F 使用同一组预设难度分数。F 以模型上一次看到的输入长度估计可复用量，未考虑缓存驱逐或副本变化。估计值单独存放，绝不填入观测字段。该实验测量缓存行为，不证明模型回答质量、路由优越性或真实 Agent 任务成功率。

受控回放可只选择需要的组、固定助手历史，并在指定轮插入确定性工具输出：

```bash
python -m step_router cache --dry-run --groups A,C --history-mode fixed --tool-output-turns 3 --task-mode information-extraction
python -m step_router cache --mock --groups A,C --history-mode fixed --tool-output-turns 3 --task-mode information-extraction --stream
```

以上命令均离线执行。默认仍为 A–D 组、真实回答历史、推理任务，且不发送 `reasoning_effort`。真实运行需另行确认额度；实验串行执行、首次失败即停止，不自动重试或回退端点。

组名必须是 A–G 中的单个字母。双模型计划在传输前拒绝相同的 provider model ID；仅 A 或 B 的单模型运行仍允许。F 组在选模前估计新增输入（包括工具输出），并将估计值与实际 usage 分开记录。G 组增加可配置的一步未来缓存惩罚，仅通过显式 `--groups G` 启用，并保留高难度任务强制 Step 5 的能力约束。

在线探测和离线模拟均按运行创建独立目录。run.json 记录实验参数，turns.jsonl 记录每轮指标，summary.csv 和 report.html 展示汇总。导入只生成后两项。命中率使用总命中量除以总输入量，失败或缺失数据的组显示为空。首个推理片段、首个正文片段（ttft_ms）、首个任意有效片段（first_delta_ms）和端到端耗时分别记录。字段含义参见 [Chat Completions API](https://platform.stepfun.com/docs/zh/api-reference/chat/chat-completion-create)。

## 验收保护

- 分别校验请求模型、Router 选中模型和响应模型；Router 响应必须来自 `upstream`，身份不符立即停止。
- SSE 返回 `error` 事件时，即使已有部分正文和 `[DONE]` 也判定失败；双模型实验在请求前拒绝相同的 provider model ID。
- 报告区分 planned、attempted、successful 和 failed。失败或不完整的运行保留原始记录，但不发布汇总缓存、Token 或延迟指标。
- 逐请求分别记录传输成功、模型身份一致、生成完成和缓存可观测；SSE 首末事件时间在读取流时采集，不代表服务端推理耗时。
- 分模型报告区分非零命中概率、命中条件下的缓存量，以及包含 miss 的无条件 Token 加权命中率。
- dry-run 与 `run.json` 记录有效的非敏感实验配置，不记录凭据。
- `router-only` 在发请求前检查直调基线；缺失或参数不兼容时直接拒绝，避免无效消耗额度。
- Docker 集成测试使用唯一容器名、owner label、动态端口和临时目录，不修改用户运行态。

## 下一步

先检查固定模型连续调用能否稳定返回缓存命中量，再比较 C 组第四轮与 A 组第四轮。校准真实前缀保留时间、跨副本波动与切回成本后，再引入语义分类器，使用可执行测试衡量任务质量。
