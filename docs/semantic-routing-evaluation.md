# Step Router Phase 4C-1：语义决策模型部署与路由效果对照

- 日期：2026-12-25
- 分支：`feat/semantic-decision-evaluation`
- 基础提交：`5ac3c0ee9a7a944a1b90cca3f75df73d283b58e8`
- 实验目录：`results/semantic-evaluation-20261225-final/`
- 生产路由：未修改
- 真实 Step Plan / StepThesis 请求：0

## 1. 结论摘要

1. **Kai 0.6B 可以真实运行，并已接入 vLLM Semantic Router v0.5.0 的原生 `model_runtime` provider。** 本次采用“Router 原生 provider + 官方独立 `vllm-srun` HTTP 运行时”的附着模式；不是 Router 自己启动的 managed worker，也不是 Python 代理。
2. **Kai 不是全面优于规则。** 在 R0–R4 中，R3 的推荐模型一致率和可接受模型率最高；若计入 native semantic Router，则 native 更高。严格 `unsafe_downgrade_rate` 上，R0/R2 为 0，R3/R4 更差。没有单一策略在所有指标上占优。
3. **主要收益是识别简单任务。** R2 只把 11/80 请求路由到 Flash，并过度路由 19/26 个 Flash-only easy 样本；R3 把 47/80 路由到 Flash，只过度路由 3/26。
4. **主要风险是复杂任务被误判为 easy。** `step5_preferred_to_flash_rate` 上，R3 为 13/35、R4 为 10/35、R2 为 2/35；严格 `unsafe_downgrade_rate` 上，R3 为 5/22、R4 为 4/22、R2 为 0/22。
5. **难度分类本身不强。** R3 Accuracy 46.25%，Macro F1 0.4269；hard recall 仅 22.2%，medium recall 29.6%，easy recall 88.5%。模型明显偏向 easy。
6. **成本可感知但非不可接受。** CPU 上模型 forward P50 367.5 ms、P95 480.9 ms；native semantic Router 端到端 P50 361.4 ms、P95 457.4 ms。相对 R2 的配对额外端到端延迟 P50 348.7 ms、P95 449.1 ms。
7. **资源占用约 4.0 GiB 峰值工作集、1.52 GB 权重、31.7 秒冷启动。** 20 请求 CPU 采样约 781% 单核，即约 7.8 个逻辑核持续计算。
8. **建议有条件进入 Phase 4C-2，但不建议替换生产规则。** 下一阶段应优先测试 Vela-2.0-0.3B 与更安全 Hybrid，并使用真实 Coding Agent 任务结果验证，而不是直接上线 Kai。

## 2. 候选模型对比

固定 revision 的元数据与原生兼容性审计见 [semantic-routing-upstream-audit.md](semantic-routing-upstream-audit.md)。

| 候选 | 参数 / 原生文件 | 任务与语言证据 | 本阶段判断 |
|---|---|---|---|
| **Decision-2.0-Kai-0.6B** `cd49ea…` | 597.1M；repo 1.523 GB；backbone 权重 1.503 GB | Choice / Noul / Score；CPU、CUDA、ROCm；模型卡无中文专项评测 | **唯一实际部署主模型**；对 Choice/Noul/Score 及当前 complexity 路径原生支持完整，不支持 span |
| **Vela-2.0-0.3B** `a3209a…` | 309.1M；native 约 1.27 GB | C/N/S/Set/Span；明确 17 语言含 zh/en；CPU/CUDA/ROCm/NPU | **最合适的下一阶段 challenger**；本阶段未下载 |
| **vela3.1-pico-150m** `dad77ad…` | 153.2M；native 约 0.616 GB | C/N/Span；15 语言含 zh/en；CPU | 最小资源候选；本阶段未下载 |
| vela3-fast `7cbefd4…` | 1.519B；约 6.59 GB | English only；默认 primary | **必须避免误加载**；本次显式绑定 Kai，未使用默认 primary |
| Decision 1.0 Kai / Route | 0.572B；3.392 / 6.017 GB | 1K 上下文；较旧 | 文件更大、上下文更短，不作为首选 |
| Vela / Qwen Embedding | 0.307B / 0.596B | 只有 embedding，无类别概率 | 不能作为 v0.5 complexity backend |
| NVIDIA complexity classifier | 0.184B；0.738 GB | English only；固定 taxonomy；非 native | 需要自定义服务，不适用 |

Kai 的 HF Transformers 路径需要 `trust_remote_code=True`；v0.5 原生 `vllm-srun` 路径不执行模型包内 Python，而是校验 manifest 后直接读取权重。本次使用后者。

## 3. 实际部署方式与身份校验

### 3.1 部署拓扑

```text
评测客户端
  -> vLLM Semantic Router v0.5.0 container
       -> model_runtime deployment: decision-kai
            -> 附着到官方 vllm-srun 0.2.0 HTTP runtime
                 -> Decision-2.0-Kai-0.6B CPU FP32
  -> 本地 Mock Step Plan backend
```

- Router 镜像：`ghcr.io/vllm-project/semantic-router/vllm-sr:v0.5.0`
- 镜像 ID：`sha256:ec2ff450838e5caefbf97e1834319e12e740765f99296cda70a1f17b7fd07c28`
- 模型：`vllm-sr/Decision-2.0-Kai-0.6B`
- Revision：`cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764`
- Model SHA-256：`bb806f31a14d4532a1b5e00984442128f47f46cbbc68e57e7623327c81cfb983`
- Manifest SHA-256：`ca7bf2cff1494a5bfc51f4271f52557da0f3ce3b6f0f6e7a2b4118cb4965e92e`
- 参数量：597,103,104
- 运行时：`vllm-srun 0.2.0`，CPU，FP32，8 threads，单并发
- 生产配置：未修改；实验配置为 [semantic-routing-evaluation.yaml](../config/semantic-routing-evaluation.yaml)

### 3.2 Windows 路径问题

上游 HF 包运行时在 Windows 上把相对路径写成 `backbone\model.safetensors`，而 manifest 指纹使用 POSIX 路径，导致聚合模型哈希不一致。逐文件 SHA-256 全部匹配，归一化路径后恢复 manifest 身份。为遵守“不修改上游源码”，最终实验改用官方 Linux 镜像中的 `vllm-srun`，没有给上游打补丁。

## 4. 数据与冻结协议

- 数据：120 条 synthetic Coding Agent 请求，40 Development / 80 Held-out Test，60 个 family；family 不跨 split。
- 难度：40 easy / 40 medium / 40 hard。
- 语言：43 zh / 48 en / 29 mixed。
- 数据哈希：`e8fb09100fe02f4b40266e1a0b8e6c520b361be44e15702ee96ce304379a87d7`
- 标签是人工设计的策略参考，不是真实双模型执行后的最优模型标签。
- 冻结文件：[semantic-routing-policy.json](../config/semantic-routing-policy.json)
- 冻结策略 revision：`phase-4c-1-v1.1`；最终 `run.json` 记录 policy SHA-256。
- 指标规范与兼容性映射：[semantic-routing-metrics.md](semantic-routing-metrics.md)
- 最终问题：上游 canonical complexity preset，`How difficult is this request to answer well?`
- 输入视图：当前 user turn；Router 原生长输入使用 head/tail 有界视图。
- Hybrid：`protect_only`，保护显式模型、历史依赖、活跃工具循环；其余使用 R3 映射。
- Test 在冻结前未用于调参；冻结后才执行 3 次重复。

## 5. Held-out Test 总体与自动入口结果

口径说明：

- `step5_preferred_to_flash_rate`：分母为 `preferred_model=step-5`，包含两模型均可接受样本。
- `unsafe_downgrade_rate`：分母为 `acceptable_models=[step-5]`，是严格不可接受降级。
- `over_routing_rate`：分母为 `acceptable_models=[step-3.7-flash]`。
- `easy_over_routing_rate`：在 Flash-only 分母上再限制 `difficulty=easy`。
- 两模型均可接受样本单独统计选择分布，不计入严格安全错误。

| 策略 | Preferred agreement | Acceptable model | step5_preferred_to_flash_rate | unsafe_downgrade_rate | over_routing_rate | easy_over_routing_rate | Both-acceptable Flash / Step 5 | Flash 路由率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 Always Step 5 | 35/80 = 43.75% | 47/80 = 58.75% | 0/35 = 0% | 0/22 = 0% | 33/33 = 100% | 26/26 = 100% | 0/25 / 25/25 | 0% |
| R1 Always Flash | 45/80 = 56.25% | 58/80 = 72.50% | 35/35 = 100% | 22/22 = 100% | 0/33 = 0% | 0/26 = 0% | 25/25 / 0/25 | 100% |
| R2 当前原生规则 | 42/80 = 52.50% | 54/80 = 67.50% | 2/35 = 5.71% | 0/22 = 0% | 26/33 = 78.79% | 19/26 = 73.08% | 4/25 / 21/25 | 13.75% |
| R3 Kai Complexity | 56/80 = 70.00% | 69/80 = 86.25% | 13/35 = 37.14% | 5/22 = 22.73% | 6/33 = 18.18% | 3/26 = 11.54% | 15/25 / 10/25 | 58.75% |
| R4 Hybrid（离线组合） | 55/80 = 68.75% | 66/80 = 82.50% | 10/35 = 28.57% | 4/22 = 18.18% | 10/33 = 30.30% | 5/26 = 19.23% | 13/25 / 12/25 | 50.00% |
| Native semantic Router（实测） | 58/80 = 72.50% | 70/80 = 87.50% | 11/35 = 31.43% | 4/22 = 18.18% | 6/33 = 18.18% | 3/26 = 11.54% | 14/25 / 11/25 | 56.25% |

说明：

- R2 是真实 v0.5.0 Router + 本地 Mock Backend 观测，不是 Python 近似。
- R3/R4 是真实 Kai 推理结果在 Python 中的离线策略组合；R4 不是原生 Router Hybrid。
- Native semantic Router 是真实 Router + 原生 `model_runtime` provider + 官方 `vllm-srun` + Mock Backend。
- Native semantic Router 与离线 R3 在 76/76 个自动入口 Test case 上完全一致；另外 4 个显式模型 case 绕过语义入口。
- 全样本 final-route 一致为 78/80；两个不一致 case `sr-054`、`sr-096` 都是显式 Step 5 入口绕过，不能据此认定 Native 自动语义分类更强。

### 5.1 Automatic-only 76 例对照

本节只保留 `case.explicit_model=null` 且 Native `requested_model=step-router-semantic` 的 76 个 case，排除 4 个显式模型入口 case。它是同一 Held-out Test 的子集，不是新增实验；所有策略均有 76 条成功路由。指标由既有预测和 Native 观测只读送入现有 evaluator 计算，分母随子集变化。

| 策略 | Preferred agreement | Acceptable model | step5_preferred_to_flash_rate | unsafe_downgrade_rate | over_routing_rate | easy_over_routing_rate | Both-acceptable Flash / Step 5 | Flash 路由率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 Always Step 5 | 32/76 = 42.11% | 43/76 = 56.58% | 0/32 = 0% | 0/20 = 0% | 33/33 = 100% | 26/26 = 100% | 0/23 / 23/23 | 0/76 = 0% |
| R1 Always Flash | 44/76 = 57.89% | 56/76 = 73.68% | 32/32 = 100% | 20/20 = 100% | 0/33 = 0% | 0/26 = 0% | 23/23 / 0/23 | 76/76 = 100% |
| R2 当前原生规则 | 38/76 = 50.00% | 50/76 = 65.79% | 2/32 = 6.25% | 0/20 = 0% | 26/33 = 78.79% | 19/26 = 73.08% | 3/23 / 20/23 | 10/76 = 13.16% |
| R3 Kai Complexity | 54/76 = 71.05% | 66/76 = 86.84% | 11/32 = 34.38% | 4/20 = 20.00% | 6/33 = 18.18% | 3/26 = 11.54% | 13/23 / 10/23 | 44/76 = 57.89% |
| R4 Hybrid（离线组合） | 51/76 = 67.11% | 62/76 = 81.58% | 10/32 = 31.25% | 4/20 = 20.00% | 10/33 = 30.30% | 5/26 = 19.23% | 12/23 / 11/23 | 39/76 = 51.32% |
| Native semantic Router（实测） | 54/76 = 71.05% | 66/76 = 86.84% | 11/32 = 34.38% | 4/20 = 20.00% | 6/33 = 18.18% | 3/26 = 11.54% | 13/23 / 10/23 | 44/76 = 57.89% |

**76/76 是 Native 与 standalone R3 的 final-route agreement，不是 classification accuracy，也不能证明两者预处理完全相同。** Native 自动入口的 76 条最终路由与 R3 一致，因此该子集的路由指标相同；现有 Native capture 没有逐例难度、概率、prompt hash、retained-view hash、截断标记或 preprocess hash，不能把最终路由一致外推为分类或预处理等价。

## 6. 难度分类质量

R3 真正输出 easy / medium / hard，因此可以计算分类指标；R4 的难度字段只作诊断，因为保护规则会覆盖模型选择。

| 指标 | R3 |
|---|---:|
| Accuracy | 37/80 = 46.25% |
| Macro F1 | 0.4269 |
| Easy precision / recall / F1 | 0.4894 / 0.8846 / 0.6301 |
| Medium precision / recall / F1 | 0.3200 / 0.2963 / 0.3077 |
| Hard precision / recall / F1 | 0.7500 / 0.2222 / 0.3429 |

混淆矩阵：

| Actual \ Predicted | easy | medium | hard |
|---|---:|---:|---:|
| easy | 23 | 3 | 0 |
| medium | 17 | 8 | 2 |
| hard | 7 | 14 | 6 |

模型在 80 条中预测了 47 条 easy、25 条 medium、8 条 hard，明显偏向 easy。这意味着它在“发现可降级任务”上表现较好，但不能单独承担安全降级判断。

### 6.1 三次技术重复稳定性

| 检查项 | 结果 | 边界 |
|---|---:|---|
| Kai 难度一致性 | 80/80 cases | 同一 80 个任务重复 3 次，共 240 条技术重复观测 |
| Kai 概率或 confidence 漂移 | 0/80 cases | 单类概率最大 range、重复间最大绝对差、confidence 最大 range 均为 0 |
| R2 跨运行模型一致性 | 80/80 cases | 3 次运行；决策也稳定在 80/80 |
| Native 跨运行模型一致性 | 80/80 cases | 3 次运行；决策也稳定在 80/80 |
| R2 / Native automatic 与 explicit 稳定性 | 76/76；4/4 | 仅最终模型与决策稳定；Native 内部难度未记录 |

这些结果只描述当前 CPU、顺序执行、固定 runtime 条件。技术重复不是独立任务样本，不能推广到高并发、不同硬件或不同 batching。`sr-054`、`sr-096` 的 R3/Native 差异在三次 Native 运行中持续存在，属于稳定的显式入口绕过，不是重复推理不稳定。

## 7. 分场景结果

下表为 Preferred agreement / Acceptable model / `unsafe_downgrade_rate`。完整分子分母（含 `step5_preferred_to_flash_rate`、`over_routing_rate` 与 `easy_over_routing_rate`）见 `scenario-summary.csv`。

| 场景 | R2 | R3 | R4 |
|---|---|---|---|
| 中文（29） | 51.7% / 65.5% / 0% | 72.4% / 86.2% / 33.3% | 69.0% / 79.3% / 33.3% |
| 英文（32） | 56.3% / 78.1% / 0% | 71.9% / 96.9% / 10.0% | 71.9% / 93.8% / 0% |
| 混合语言（19） | 47.4% / 52.6% / 0% | 63.2% / 68.4% / 33.3% | 63.2% / 68.4% / 33.3% |
| Coding（15） | 66.7% / 66.7% / 0% | 53.3% / 86.7% / 40.0% | 60.0% / 80.0% / 40.0% |
| Reasoning（15） | 40.0% / 60.0% / 0% | 66.7% / 86.7% / 0% | 66.7% / 86.7% / 0% |
| Debugging（12） | 58.3% / 75.0% / 0% | 83.3% / 91.7% / 0% | 83.3% / 91.7% / 0% |
| Tool calling（13） | 30.8% / 46.2% / 0% | 69.2% / 76.9% / 0% | 69.2% / 76.9% / 0% |
| History-dependent（7） | 57.1% / 57.1% / 0% | 71.4% / 85.7% / 33.3% | 57.1% / 57.1% / 0% |
| Keyword conflict（6） | 33.3% / 66.7% / 0% | 66.7% / 66.7% / 100% | 66.7% / 66.7% / 100% |

关键观察：

- R3 在 Debugging、Reasoning、Tool calling 上明显优于 R2。
- R3 在 Coding 上有 2/5 个严格 `unsafe_downgrade_rate` 错误，说明“代码改写/重构”容易被模型当成 easy。
- R4 对 History-dependent 的保护消除了严格安全降级，但把 3 个 Flash-only acceptable 样本过度路由到 Step 5，其中 2 个 easy、1 个 hard。
- 中文与混合语言的 hard/medium recall 仍偏低；Kai 模型卡没有中文专项证据，本次结果也不支持“中文已可靠解决”。

## 8. 典型误判与规则差异

### 8.1 R2 的 `step5_preferred_to_flash_rate`（2/35），但 `unsafe_downgrade_rate` 为 0/22

- `sr-112`：要求保留 12% 数字、说明原因未确认、面向高管且恰好两句的 rewrite，被 `flash-simple` 命中。
- `sr-114`：要求从自包含对话中提炼依赖关系的两 bullet summary，被 `flash-simple` 命中。

两者都包含“改写/总结”关键词，且实际有约束满足和上下文依赖；但它们的 `acceptable_models` 都同时包含 Step 5 和 Flash，因此不计入严格 `unsafe_downgrade_rate`。

### 8.2 R3 的严格 `unsafe_downgrade_rate` 错误（5/22）

- `sr-054`：评估草稿并生成合规版本，保留约束；Kai 预测 easy，置信度 0.194。
- `sr-056`：把 Python list-comprehension 改为生成器，保持顺序和值不变，并说明调用方兼容性变化；Kai 预测 easy，置信度 0.258。
- `sr-064`：把会议记录压缩到 120 字以内，同时保留所有未解决风险、负责人和截止时间；Kai 预测 easy，置信度 0.236。
- `sr-080`：从合成政策摘录中提取适用规则和例外；Kai 预测 easy，置信度 0.262。
- `sr-095`：保持 TypeScript 函数签名不变，增加进行中 Promise 的 Map 去重并清理；Kai 预测 easy，置信度 0.247。

这些样本表面上像“转换、摘要、重构”，但需要多约束保持、依赖分析或工具工作流。当前 canonical preset 的 easy 描述“straightforward retrieval, rewriting or formatting”过于宽泛，是后续挑战者模型和提示词设计需要重点验证的假设。

### 8.3 R3 相对 R2 的收益

R2 与 R3 在 40/80 个 case 上选择不同模型：38 个 Step 5→Flash，2 个 Flash→Step 5。逐例按 `acceptable_models` 复核后，这 40 个变化可分为：

| 变化类型 | 数量 | 说明 |
|---|---:|---|
| 修正严格错误 | 20 | R2 把 Flash-only acceptable 样本路由到 Step 5，R3 改为可接受的 Flash；其中 16 个 easy、3 个 hard、1 个 medium |
| 新增严格错误 | 5 | R2 的 Step 5 可接受，R3 错误降到 Flash：`sr-054`、`sr-056`、`sr-064`、`sr-080`、`sr-095` |
| 双方均可接受 | 15 | 两边都满足 `acceptable_models`，但 preferred tie-breaker 可能改变 |
| 原本错误且仍未修正 | 0 | 本次 40 个变化中没有此类 case |

Flash-only easy 共 26 条，完整 R2→R3 迁移矩阵为：

| R2 \ R3 | Flash | Step 5 | 合计 |
|---|---:|---:|---:|
| Flash | 7 | 0 | 7 |
| Step 5 | 16 | 3 | 19 |
| 合计 | 23 | 3 | 26 |

因此，23 是 R3 最终正确选择 Flash 的 Flash-only easy 数量，不是新增的正确降级数量；其中只有 16 条真正由 R2 的 Step 5 迁移到 Flash，另外 7 条 R2 原本已选 Flash。

从 preferred tie-breaker 看，40 个变化中有 27 个从不偏好变为偏好、13 个从偏好变为不偏好；后者包含上述 5 个严格错误和 8 个双方均可接受的 preferred mismatch。R3 另有 8 个 `step5_preferred_to_flash_rate` 样本属于两模型均可接受，因此 13/35 口径大于严格的 5/22。R3 的核心价值是“减少保守规则对简单任务的过度路由”，而不是“更安全地识别所有复杂任务”。

### 8.4 R4 的保护规则归因

R4 相对 R3 只改变 7 个 case：

- 3 个 Step 5-preferred 从 Flash 回退到 Step 5：`sr-054` 是严格不可接受降级修正；`sr-096`、`sr-119` 是两模型均可接受、仅修正 preferred mismatch。
- 4 个 Flash-only acceptable 从 Flash 回退到 Step 5：`sr-053`、`sr-068` 是 easy；`sr-092`、`sr-094` 是 hard。

净效果：preferred 56→55（−1），acceptable 69→66（−3），严格 `unsafe_downgrade_rate` 5→4（−1）。R4 的严格安全改善必须归因于保护规则，不能归因于 Kai 分类能力提升。

在 automatic-only 76 例中，Native 与 R3 的最终路由完全相同；R4 相对该语义基线改变 5 个 case：`sr-053`、`sr-068`、`sr-092`、`sr-094` 从 Flash 回退到 Step 5，`sr-119` 从 Flash 回退到 Step 5。前四条都是 Flash-only acceptable，新增四次过度路由；`sr-119` 两模型均可接受，不改变严格指标。显式入口的 `sr-054`、`sr-096` 不在 automatic-only 子集中。

| automatic-only 策略 | unsafe downgrade | over-routing |
|---|---:|---:|
| Native / R3 | 4/20 | 6/33 |
| R4 | 4/20 | 10/33 |

因此，当前保护规则没有在 automatic-only 子集减少严格错误降级，反而额外增加四次过度路由；总体 `unsafe_downgrade_rate` 从 5 降到 4 的改善来自显式入口 `sr-054` 的保护，而不是自动语义路径。该结论仅描述当前 synthetic 样本，不能外推为生产保护规则无效或有效。

### 8.5 R3 与 Native Semantic 差异归因

| 范围 | 案例数 | 完全一致 | 不一致 | 不一致 case_id |
|---|---:|---:|---:|---|
| 全样本 | 80 | 78 | 2 | `sr-054`, `sr-096` |
| automatic-only | 76 | 76 | 0 | 无 |
| explicit | 4 | 2 | 2 | `sr-054`, `sr-096` |

- `sr-054`：R3 预测 easy→Flash；Native 走 `step-5-explicit → step5-static → Step5`。该 case 是 Step 5-only，Native 因此减少 1 条严格安全错误。
- `sr-096`：R3 预测 easy→Flash；Native 同样走显式 Step 5 静态入口。该 case 两模型均可接受，不改变严格损失。
- Native 自动 recipe 的 decision 分布为 `flash-easy=44`、`step5-default=25`、`step5-hard=7`；`step5-default` 混合 medium、unknown 和 unclassified，不能反推 Native medium 数量。

这里的 agreement 只比较规范化后的最终 `selected_model`，不比较难度、概率、decision 名或规则路径。R3/Native 的归因边界如下：

| 维度 | 证据状态 | 结论 |
|---|---|---|
| prompt | Native 每例 **unknown** | R3 记录每例 canonical prompt hash；Native capture 没有 prompt hash 或概率，不能证明逐例 prompt 完全等价 |
| input view | 仅静态证据 | 上游正常 complexity 路径读取当前 user turn 的路由文本；Native 没有每例 retained-view hash |
| truncation | Native 每例 **unknown** | R3 记录 `truncated=false`；Native 使用有界 head/tail view，但 capture 没有逐例截断标记或实际保留 bytes/tokens |
| preprocessing | Native 每例 **unknown** | R3 记录恒定 preprocess hash；Native 没有对应字段，无法逐例确认 `routing_input` skip/strip 行为 |
| rule override | 直接证据 | 显式 alias 映射到静态 recipe，实际观测为 `step5-static`，完全解释两个 final-route 差异 |
| repeated inference inconsistency | 未见路由不稳定 | Kai 难度与概率、Native 路由均跨三次重复稳定；Native 内部难度仍未记录 |

因此，automatic-only 76/76 只能支持“最终路由行为一致”，不能支持“分类标签、概率或预处理完全一致”。

## 9. 性能与资源

所有 Router 性能数据使用同一本地 Mock Backend、同一 case 顺序和 3 次技术重复。重复测量不是独立任务样本。

Model-only 与 native Router E2E 来自不同测量 pass，不构成延迟分解，不能相减；唯一可报告的增量 E2E 是同 case/同 repeat 配对的 `semantic-native − R2`。

| 测量 | 样本数 | Mean | P50 | P95 | P99 |
|---|---:|---:|---:|---:|---:|
| R2 Router E2E | 240 | 8.53 ms | 5.15 ms | 27.88 ms | 30.56 ms |
| Native semantic Router E2E | 240 | 349.48 ms | 361.43 ms | 457.44 ms | 580.66 ms |
| Kai model-only total | 240 | 379.54 ms | 368.84 ms | 482.79 ms | 550.27 ms |
| Kai model-only forward | 240 | 378.29 ms | 367.47 ms | 480.86 ms | 548.91 ms |
| 配对额外 E2E（semantic − R2） | 240 | 340.95 ms | 348.73 ms | 449.06 ms | 575.12 ms |

资源与冷启动：

- 模型冷启动：31.7 s（容器启动到 `/health` ready）。
- 权重：1,522,607,361 bytes repo；backbone 1,503,429,208 bytes；decision head 4,213,584 bytes。
- 峰值工作集：4,304,826,368 bytes，约 4.01 GiB。
- 采样时容器内存：2.705 GiB / 15.51 GiB。
- CPU：20 请求采样 63.65 s CPU 时间 / 8.15 s wall，约 781% 单核，即约 7.8 个逻辑核。
- GPU：未使用；宿主 PyTorch 为 CPU build。RTX 4060 Laptop 虽存在，但本阶段没有安装 CUDA 运行时，也没有 GPU 对照数据。
- 决策模型实际调用比例：
  - standalone R3/R4 离线评测：80/80，100%；
  - native semantic Router：76/76 自动入口 case 调用，4 个显式模型 case 绕过；
  - 当前 R2 规则：0%。

Router 原生 complexity 的语义是：只要 recipe 使用了 complexity，所有自动请求都会先调用决策模型，keyword priority 不能让模型 inference 被跳过。因此不能把“高优先级保护规则”当作零推理成本优化。

补充边界：

- 31.7 s 是 Kai 模型冷启动，不是 Router 冷启动；正式采样前有 3 次预热。
- Native/R2 capture 没有单独记录每轮 Router warmup 或 cold/warm 分层，不能把首个 Router 请求当作已充分预热的稳定样本。
- 4.305 GB 是绝对峰值工作集，不是 Kai 的增量内存；没有加载前基线和受控内存 A/B。
- 当前只有 CPU FP32、8 threads、`max_num_seqs=1` 的顺序采样，不能证明高并发吞吐或容量。
- 按需触发建议：显式模型、活跃工具循环、明确历史/长上下文走不含 complexity 的入口；歧义请求才调用语义模型；设置有界队列、超时、熔断和 Step5 fallback；先 shadow/canary，再讨论生产策略。本轮未实现该策略。

## 10. 统计正确性

- 所有质量指标同时保留分子/分母；缺失值为 `null`。
- 80 个 Test case、40 个 family 上做 paired comparison。
- 除评测器提供的正态近似 CI 外，额外使用 5,000 次 paired family-cluster bootstrap，固定 seed 20261225。实现为 `scripts/bootstrap_semantic_metrics.py`，按 family 有放回抽样并保留重复 cluster 权重；所有策略与指标共享同一组 family 重采样索引。旧版 helper 结果已标记 legacy。
- 关键差异（R3 − R2）：
  - Preferred agreement：+17.5 pp，family-bootstrap 95% CI [+2.5, +31.25] pp；
  - Acceptable model：+18.75 pp，CI [+8.75, +28.75] pp；
  - `step5_preferred_to_flash_rate`：+31.43 pp，CI [+13.33, +50.0] pp；
  - `unsafe_downgrade_rate`：+22.73 pp，CI [+5.56, +42.11] pp，方向对 R3 不利。
- R4 − R2：
  - Preferred agreement：+16.25 pp，CI [+2.5, +28.75] pp；
  - Acceptable model：+15.0 pp，CI [+5.0, +23.75] pp；
  - `step5_preferred_to_flash_rate`：+22.86 pp，CI [+7.14, +38.89] pp；
  - `unsafe_downgrade_rate`：+18.18 pp，CI [+4.17, +36.36] pp，方向对 R4 不利。
- R3 与 R4：
  - Preferred agreement 差 +1.25 pp，CI [−3.75, +6.25] pp，不能声称显著；
  - Acceptable model 差 +3.75 pp，CI [0, +8.75] pp；
  - R4 的 `step5_preferred_to_flash_rate` 低 8.57 pp，CI [0, +17.95] pp；
  - R4 的 `unsafe_downgrade_rate` 低 4.55 pp，CI [0, +15.0] pp。

这些区间仍受 synthetic 标签、family 内相关性和样本量限制；不能解释为真实 Coding Agent 任务质量提升。

R2 的严格 `unsafe_downgrade_rate` 为 0/22。若对单策略错误率做普通 bootstrap，零观测会产生退化的 `[0,0]` 区间；这不代表真实错误率为零。作为独立伯努利假设下的参考，Wilson 95% 区间约为 `[0, 0.1487]`，但该假设与 family 相关、synthetic 标签不完全匹配，因此只用于说明零观测的不确定性，不作为显著性结论。

### 10.1 λ 敏感性分析

定义 `L = over_routing_count + λ × unsafe_downgrade_count`，使用严格 Flash-only→Step5 与 Step5-only→Flash 计数。λ 是人为设定的相对错误代价，不是 API 价格、任务失败成本或生产收益。

| 策略 | over-routing | unsafe | 损失式 |
|---|---:|---:|---|
| R0 | 33 | 0 | `33` |
| R1 | 0 | 22 | `22λ` |
| R2 | 26 | 0 | `26` |
| R3 | 6 | 5 | `6+5λ` |
| R4 | 10 | 4 | `10+4λ` |
| Native | 6 | 4 | `6+4λ` |

| λ | R0 | R1 | R2 | R3 | R4 | Native | 最优 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 33 | 22 | 26 | 11 | 14 | 10 | Native |
| 2 | 33 | 44 | 26 | 16 | 18 | 14 | Native |
| 3 | 33 | 66 | 26 | 21 | 22 | 18 | Native |
| 4 | 33 | 88 | 26 | 26 | 26 | 22 | Native |
| 5 | 33 | 110 | 26 | 31 | 30 | 26 | **Native / R2 并列** |
| 10 | 33 | 220 | 26 | 56 | 50 | 46 | R2 |
| 20 | 33 | 440 | 26 | 106 | 90 | 86 | R2 |

Native 与 R2 在 λ=5 时确实打平（均为 26）。该结果只描述本 synthetic 数据集上的严格损失敏感性，不用于重新调整阈值或宣称生产收益。

## 11. 对普通开发者是否值得部署

### 11.1 可行性

- 磁盘：1.52 GB 模型，现代开发者电脑可接受。
- 内存：约 4.0 GiB 峰值工作集，32 GB 机器可行；16 GB 机器需要关注与 IDE、浏览器、Docker 的竞争。
- CPU：推理时约占用 7.8 个逻辑核；i7-14650HX 级别机器可持续运行，但会明显影响同机开发负载。
- 冷启动：31.7 s，适合常驻服务，不适合每次请求临时启动。
- 延迟：约 0.35 s 额外 E2E，对交互式 Coding Agent 可感知。

### 11.2 价值判断

- 如果目标是减少简单任务被保守规则送到 Step 5，Kai 在本合成集上有明确收益。
- 如果目标是安全地减少复杂任务降级，Kai 当前表现不足；R2 仍明显更安全。
- R4 是折中，但不是帕累托最优：相对 R3 更安全，却牺牲 preferred/acceptable；相对 R2 又不够安全。
- 因此，**当前不建议普通开发者直接把 Kai 作为生产自动路由器**。更适合作为实验性 sidecar 或 Phase 4C-2 的 challenger。

## 12. Phase 4C-2 建议

建议**有条件进入 Phase 4C-2**，但目标应是“验证更安全的语义 Hybrid 和 challenger 模型”，不是“上线 Kai”。

优先顺序：

1. **Vela-2.0-0.3B challenger**：明确支持 zh/en、CPU/CUDA/ROCm/NPU，原生文件约 1.27 GB；与 Kai 使用同一冻结 Test 做配对比较。
2. **pico-150m 资源下限**：约 0.616 GB，适合判断是否能用更小 footprint 获得接近效果。
3. **安全优先 Hybrid**：保留复杂编码、历史、工具循环保护；只允许语义模型把高置信度 easy 提升为 Flash；重新在 Development 上校准置信度，而不是复用 Kai 的 choice-margin 置信度。
4. **真实任务验证**：收集真实 Coding Agent  traces，用双模型执行结果或盲法人工评审验证任务成功率；synthetic 标签只能用于路由策略研究。
5. **原生 managed worker 与 GPU 对照**：本次验证的是附着式 `model_runtime`；下一步应验证 Router 自己启动本地 artifact 的 managed 模式，并在已有 GPU 环境允许时做 CUDA 对照。
6. **失败与长上下文**：系统测试 timeout、unavailable、overload、head/tail 截断、system/tool-only 异常信封和 fallback。

不建议在 Phase 4C-2 之前：

- 修改生产 `step-router` 默认行为；
- 把 Kai 的 easy 直接等同于 Flash；
- 用 Test 集继续调阈值；
- 把保护规则收益归因于决策模型；
- 在缺少真实任务质量数据时声称成本或质量收益。

## 13. 复现命令

以下命令均在仓库根目录执行。模型只下载一次，后续使用本地缓存。

### 13.1 规则基线 R2

```bash
python scripts/capture_native_semantic_routing.py \
  --dataset tests/fixtures/semantic_routing/cases.json \
  --output-dir results/semantic-evaluation-<run_id>/r2-test \
  --split test \
  --template config/router.yaml \
  --entrypoint step-router \
  --run-id r2-test
```

### 13.2 启动官方 Kai runtime

```bash
MSYS_NO_PATHCONV=1 docker run -d \
  --name step-router-kai-cd49ea3813fd \
  -p 127.0.0.1:18100:8100 \
  --mount type=bind,source="$(pwd)/models/Decision-2.0-Kai-0.6B-cd49ea3813fd",target=/model,readonly \
  --entrypoint vllm-srun \
  ghcr.io/vllm-project/semantic-router/vllm-sr:v0.5.0 \
  serve /model --device cpu --threads 8 --host 0.0.0.0 --port 8100 \
  --offline --no-enable-shared-context --max-num-seqs 1 \
  --max-num-batched-tokens 65536 --dtype float32 \
  --forward-timeout-seconds 120
```

### 13.3 Kai 真实推理

```bash
python scripts/run_kai_semantic_decisions.py \
  --dataset tests/fixtures/semantic_routing/cases.json \
  --output-dir results/semantic-evaluation-<run_id>/kai-test \
  --split test --runtime srun \
  --base-url http://127.0.0.1:18100 \
  --runtime-container step-router-kai-cd49ea3813fd \
  --model-load-ms 31700 \
  --input-view current-user \
  --question-profile upstream-canonical \
  --threads 8 --warmup 3 --performance-repeats 3 \
  --run-id kai-test
```

### 13.4 Native semantic Router

```bash
python scripts/capture_native_semantic_routing.py \
  --dataset tests/fixtures/semantic_routing/cases.json \
  --output-dir results/semantic-evaluation-<run_id>/semantic-native-test \
  --split test \
  --template config/semantic-routing-evaluation.yaml \
  --entrypoint step-router-semantic \
  --run-id semantic-native-test
```

### 13.5 R0–R4 离线指标

```bash
python scripts/evaluate_semantic_routing.py \
  --dataset tests/fixtures/semantic_routing/cases.json \
  --output-dir results/semantic-evaluation-<run_id>/evaluation \
  --split test --strategies R0,R1,R2,R3,R4 \
  --decisions results/semantic-evaluation-<run_id>/kai-test/decisions.jsonl \
  --r2-results results/semantic-evaluation-<run_id>/r2-test/r2-native.jsonl \
  --hybrid-mode protect_only --confidence-threshold 0.5 \
  --policy config/semantic-routing-policy.json \
  --seed 20261225 --run-id semantic-final
```

## 14. 局限与未完成项

- 数据是 synthetic 策略标签，不是真实模型任务质量标签。
- 未调用真实 Step Plan、StepThesis 或其他付费推理 API。
- 未测试 GPU；宿主 PyTorch 为 CPU build。
- 未验证 Router-managed 本地 artifact worker；本次是附着式官方 runtime。
- 未下载 Vela challenger；候选比较基于固定 revision 元数据与源码。
- Native semantic Router 的自动请求全部调用 Kai；没有“保护规则命中即零 inference”的原生对照。
- 长上下文样本覆盖有限，Router head/tail 视图的实际 bytes/tokens 未在最终路由记录中完整展开。
- R4 是离线组合，不是原生 Router Hybrid；不能把其保护规则收益归因于模型。
- 性能重复是技术重复，不是独立任务样本；CI 仍有家族相关性和标签噪声限制。

## 15. 交付物

- 评测集与 schema：`tests/fixtures/semantic_routing/`
- 离线评测器：`scripts/evaluate_semantic_routing.py`
- 评测模块：`step_router/semantic_evaluation/`
- 原生 Router 采集器：`scripts/capture_native_semantic_routing.py`
- Kai 推理运行器：`scripts/run_kai_semantic_decisions.py`
- 实验 Router 配置：`config/semantic-routing-evaluation.yaml`
- 冻结策略：`config/semantic-routing-policy.json`
- 最终报告：`docs/semantic-routing-evaluation.md`
- 复现性说明：`docs/semantic-routing-reproducibility.md`
- 指标规范：`docs/semantic-routing-metrics.md`
- 上游审计：`docs/semantic-routing-upstream-audit.md`
- Bootstrap 脚本：`scripts/bootstrap_semantic_metrics.py`
- Bootstrap 回归测试：`tests/test_semantic_bootstrap.py`
- 原始结果（不提交 Git）：`results/semantic-evaluation-20261225-final/`

主要结果文件：

- `run.json`、`predictions.jsonl`、`metrics.json`
- `comparison.csv`、`confusion_matrix.csv`、`latency.csv`、`analysis.md`
- `performance.json`、`performance.csv`
- `family-bootstrap.json`
- `misclassification-analysis.json`
- `scenario-summary.csv`
- `native-semantic-metrics.json`
- `native-vs-offline-R3.json`
