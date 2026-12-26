# Step Router Phase 4C-2：Kai、Vela 2.0 0.3B 与 Pico 150M 原生语义路由对照

- 日期：2026-12-26
- 分支：`feat/vela-routing-evaluation`
- 基础提交：`4f8ef48cc0ba1a7166e1ed3d07dbef042630245b`
- 生产路由：未修改
- 真实 Step Plan / StepThesis 请求：0

## 1. 结论摘要

1. **三个模型都可通过 vLLM Semantic Router v0.5.0 的原生 `model_runtime` 路径真实运行。** Vela 与 Pico 均无 manifest hash，本轮按注册表 revision、model hash 和逐文件 SHA-256 验证，没有伪造 manifest，也没有放宽 Kai 的冻结身份校验。
2. **Kai 仍是三模型中路由质量与严格安全性的综合最优者。** 在 76 条 automatic-only 主分析中，Kai 的 preferred accuracy 为 71.05%、acceptable 为 86.84%、严格 `unsafe_downgrade_rate` 为 20%；Vela 分别为 60.53%、77.63%、25%，Pico 分别为 63.16%、84.21%、40%。
3. **Vela 确实比 Kai 更快、更省模型运行时内存，但没有同时维持 Kai 的路由质量。** Vela model-only forward P50 70.58 ms（Kai 337.53 ms），P95 96.08 ms（Kai 471.78 ms）；模型运行时峰值容器内存 2.74 GB / 2.55 GiB（Kai 4.23 GB / 3.94 GiB）。Vela 的 medium/hard recall 更高，但 easy recall 更低，最终产生更多 over-routing，并多 1 条严格错误降级。
4. **Pico 是最轻的模型，但不是最快，也不能安全承担自动降级。** Pico 模型运行时峰值容器内存 1.61 GB / 1.50 GiB、冷启动中位数 10.1 s，均为三模型最低；但 forward P50 86.42 ms、P95 143.47 ms，慢于 Vela。Pico 的 hard recall 为 0，严格错误降级 8/20，最适合作为 shadow/高置信度 easy 检测候选，不适合作为唯一自动路由器。
5. **R2 仍是严格安全基线，但过度路由严重。** R2 的严格错误降级为 0/20，但 over-routing 为 26/33、preferred accuracy 仅 50%。历史 Native E2E P95 28.89 ms 仅作为未验证点估计保留，不能作为最终延迟基线。三个语义模型都显著减少过度路由，同时新增严格错误降级。
6. **Standalone Pareto 前沿包含全部三个语义模型，没有单一模型全面占优。** Kai 占质量/安全优势，Vela 占 forward 延迟/内存中间位置，Pico 占资源下限。Native E2E 前沿的延迟目标来自历史采集器，标记为 `unverified`，仅作暂定分析。
7. **明确建议：不把 Vela 作为下一阶段唯一首选决策模型，也不替换生产规则。** 保留 Kai 作为质量与安全基线；Vela 作为延迟/内存 challenger 进入安全 Hybrid、校准和真实任务验证；Pico 仅进入 shadow 或资源受限场景。下一阶段应先验证保护规则与真实 Coding Agent 任务质量，再讨论生产采用。

## 2. 实验性质与边界

本轮复用 Phase 4C-1 的 120 条 synthetic Coding Agent 请求、60 个 family、40 Development / 80 Held-out 划分、reference labels、canonical complexity 问题、current-user 输入视图，以及固定路由映射：

- `easy -> Step 3.7 Flash`
- `medium/hard -> Step 5`

Held-out 集合在上一阶段已经使用。因此本轮是**固定基准对照实验**，不是全新盲测，不能声称发现了未见数据上的泛化能力。

标签是 synthetic 策略参考，不是真实 Step 5 / Flash 后端回答质量测量。本轮所有后端均为本地 Mock，没有调用真实 Step Plan 或 StepThesis API。

主要分析范围为 76 条 automatic-only Held-out case；全部 80 条作为补充，4 条显式入口单独报告。技术重复只用于性能描述，质量统计仅使用 `repeat_index=0`。

## 3. 模型与运行时身份

| 模型 | 固定 revision | Model SHA-256 | Manifest SHA-256 | 参数量 | 原生文件 bytes |
|---|---|---|---|---:|---:|
| Decision-2.0-Kai-0.6B | `cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764` | `bb806f31a14d4532a1b5e00984442128f47f46cbbc68e57e7623327c81cfb983` | `ca7bf2cff1494a5bfc51f4271f52557da0f3ce3b6f0f6e7a2b4118cb4965e92e` | 597,103,104 | 1,519,073,444 |
| Vela-2.0-0.3B | `a3209a50dc3ebd7e3b7520440d8fba666000f4c4` | `7e786f91413961d76a8b85318f70fea1509124fe33709a8c12d6badf8d2ccda4` | 无 | 309,114,371 | 1,270,847,803 |
| vela3.1-pico-150m | `dad77ad7a83c884b3e608a58c13cf25beba00803` | `d3421c0e7d3510bb438179369402a6e1c6ada6bdab7aa217e630e4dee380c268` | 无 | 153,207,299 | 616,411,949 |

Vela 原生运行只下载并加载：

- `calibration.json`
- `config.json`
- `model.safetensors`
- `tokenizer.json`

Pico 原生运行只下载并加载：

- `config.json`
- `model.safetensors`
- `router_questions.json`
- `tokenizer.json`
- `vela3_config.json`

逐文件 SHA-256 均与 vLLM Semantic Router v0.5.0 内置注册表一致。Vela 与 Pico 新增下载合计 1,887,259,752 bytes，低于 2GB；未下载 ONNX 重复权重、Pico 380M、默认 `vela3-fast` 或其他无关模型。Kai 复用现有权重，未重新下载。

Pico 支持 `choice/noul/span`，不支持 `score`；本轮只使用 canonical complexity `choice`，没有为 Pico 修改问题模板、阈值或其他模型协议。

### 3.1 Kai 身份补证的数据来源边界

Kai 原始三轮 standalone 记录由本地路径运行时产生，per-request API 没有返回 `revision` 和 `manifest_sha256`。这些原始记录保持不变，作为 `original_runtime_observation` 保存。随后使用现有权重构造离线 Hub 缓存，固定 repo/revision 启动，获得独立的身份卡作为 `supplemental_identity_evidence`。

`scripts/derive_verified_kai_records.py` 生成显式标记的 `derived_verified_record`：

- 原始 runtime 字段（包括 null revision/manifest、`runtime_meta`、`observed_model_identity` 和原始 `identity_validation`）不被覆盖；
- 补证身份、来源哈希和关联校验单独存放；
- 通过 case ID、repeat、model hash、prompt hash、input view、question profile、difficulty、confidence、probabilities 和 input tokens 与补采 repeat 0 质量记录关联；
- 原三轮性能记录继续独立用于延迟统计，不用补采运行替代性能数据。

冻结评测器只对带 `derived_verified_record` 标记的记录验证 `derived_verified_identity`，不会把补证字段伪装成原始运行时返回值。

### 3.2 Review 后的补证校验

PR #6 Review 后，evaluator 与 exporter 复用同一套补证校验，并新增 `evidence_version: 2`。新派生记录嵌入 supplemental observation，交叉验证原始记录、补采记录、identity card 与冻结策略；以下输入会被拒绝：supplemental `status=error`、model id 冲突、linkage case 不一致、双方使用相同但错误的 model hash、原始 revision 明确冲突、双方同时缺少 probabilities，以及 evidence identity 与 derived identity 冲突。必要 source hashes 必须存在且为小写 SHA-256；case、repeat、prompt、input view、question profile、预测、confidence、probabilities 与 input tokens 必须一致。

旧版派生记录没有嵌入 supplemental observation，因此只能通过不可变原始记录、完整 linkage、source hashes 与 identity evidence 验证，不能追溯重新证明 supplemental 内容。现有 240 条真实 Kai 派生记录与 80 条 repeat-0 记录均通过该兼容路径；新派生记录使用 version 2 的完整交叉校验。原始观测未被改写。

## 4. 运行时与环境

- Router 镜像：`ghcr.io/vllm-project/semantic-router/vllm-sr:v0.5.0`
- 镜像 ID：`sha256:ec2ff450838e5caefbf97e1834319e12e740765f99296cda70a1f17b7fd07c28`
- 模型运行时：`vllm-srun 0.2.0`，native engine
- 精度与并发：CPU FP32、8 threads、`max_num_seqs=1`、result cache 关闭
- 宿主：Windows 11 build 22631、Python 3.12.10、Docker Server 29.4.3、24 logical CPUs、34,124,718,080 bytes RAM
- 预热：3 个固定请求
- 技术重复：3 次
- 平衡运行顺序：Pico→Vela→Kai、Kai→Pico→Vela、Vela→Kai→Pico
- 后端：本地 Mock Step Plan

每个模型依次加载，完成 standalone 与 Native Router 测量后立即停止。Native capture 在正式预热前增加一次语义信号就绪探针，用于确认 Router→runtime 路径已经建立；该探针不计入测量样本。探针使用与三次 warmup 不同的输入，避免重复请求被 Router 当作相同信号复用。

Native capture 现在要求每个自动请求都具备 `complexity:difficulty` 完整概率向量，并且 argmax 与 `flash-easy`/`step5-hard`/`step5-default` 一致。HTTP 200 但缺少 complexity 的 timeout/fallback 不再计为成功分类。现有九组 Held-out 日志均满足该契约；Development 中曾出现的冷路径 timeout 保留为诊断证据，不计入正式 Held-out。

## 5. 冻结协议

Development 40 仅用于兼容性验证：

- Vela standalone 40/40、Native 40/40；automatic-only standalone/Native 最终路由 38/38。
- Pico standalone 40/40、Native 40/40；automatic-only standalone/Native 最终路由 38/38。
- 两套模型部署均显式绑定到 `complexity` recipe；实际 deployment readiness 清单只包含目标模型，没有加载默认 `vela3-fast`。

随后冻结：

- `config/semantic-routing-vela-evaluation.yaml`
- `config/semantic-routing-vela-policy.json`
- `config/semantic-routing-pico-evaluation.yaml`
- `config/semantic-routing-pico-policy.json`

Held-out 执行前未根据 Held-out 结果调整提示词、阈值或保护规则。

## 6. 对照组与有效样本

本轮对照：

1. R2 Native Rules
2. Kai standalone
3. Kai Native Semantic Router
4. Vela 2.0 0.3B standalone
5. Vela 2.0 0.3B Native Semantic Router
6. Pico 150M standalone
7. Pico 150M Native Semantic Router

主分析为 76 条 automatic-only case，覆盖 40 个 family；全部 80 条和 4 条显式入口作为补充。每个控制在性能部分有 76 × 3 = 228 条描述性观测（全样本为 80 × 3 = 240），但质量统计只使用每 case 的 `repeat_index=0`，技术重复没有扩充样本量。

完整性校验结果：

- 9 组模型运行（3 模型 × 3 重复）全部完成；
- R2 3 次重复全部完成；
- 每组 standalone 与 Native 均为 80/80 成功；
- 每组 Native 自动语义事件均包含 1 次就绪探针、3 次预热和 76 条自动请求，且全部观测到 complexity signal；
- 每组自动请求的 easy/medium/hard 概率向量完整，argmax 与最终 decision 一致；
- 4 条显式入口全部绕过语义入口；
- 三个模型与 R2 跨三次重复的难度/最终路由/decision 均稳定，未发现重复性波动；
- 无遗留运行容器。

## 7. 路由质量

### 7.1 Automatic-only 76 条（主分析）

| 对照 | Preferred | Acceptable | Step5-preferred→Flash | Strict unsafe downgrade | Over-routing | Easy over-routing | Both-acceptable Flash/Step5 | Flash rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R2 Native Rules | 38/76 (50.00%) | 50/76 (65.79%) | 2/32 (6.25%) | 0/20 (0%) | 26/33 (78.79%) | 19/26 (73.08%) | 3/23 / 20/23 | 10/76 (13.16%) |
| Kai standalone | 54/76 (71.05%) | 66/76 (86.84%) | 11/32 (34.38%) | 4/20 (20%) | 6/33 (18.18%) | 3/26 (11.54%) | 13/23 / 10/23 | 44/76 (57.89%) |
| Kai Native | 54/76 (71.05%) | 66/76 (86.84%) | 11/32 (34.38%) | 4/20 (20%) | 6/33 (18.18%) | 3/26 (11.54%) | 13/23 / 10/23 | 44/76 (57.89%) |
| Vela standalone | 46/76 (60.53%) | 59/76 (77.63%) | 11/32 (34.38%) | 5/20 (25%) | 12/33 (36.36%) | 7/26 (26.92%) | 10/23 / 13/23 | 36/76 (47.37%) |
| Vela Native | 46/76 (60.53%) | 59/76 (77.63%) | 11/32 (34.38%) | 5/20 (25%) | 12/33 (36.36%) | 7/26 (26.92%) | 10/23 / 13/23 | 36/76 (47.37%) |
| Pico standalone | 48/76 (63.16%) | 64/76 (84.21%) | 19/32 (59.38%) | 8/20 (40%) | 4/33 (12.12%) | 1/26 (3.85%) | 17/23 / 6/23 | 54/76 (71.05%) |
| Pico Native | 48/76 (63.16%) | 64/76 (84.21%) | 19/32 (59.38%) | 8/20 (40%) | 4/33 (12.12%) | 1/26 (3.85%) | 17/23 / 6/23 | 54/76 (71.05%) |

相对 R2，Kai/Vela/Pico 的 over-routing 分别减少 20/14/22 条，但严格错误降级分别增加 4/5/8 条。Pico 最少过度路由，却付出最高的严格安全代价。

### 7.2 全部 80 条（补充）

| 对照 | Preferred | Acceptable | Step5-preferred→Flash | Strict unsafe downgrade | Over-routing | Easy over-routing | Both-acceptable Flash/Step5 | Flash rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R2 Native Rules | 42/80 (52.50%) | 54/80 (67.50%) | 2/35 (5.71%) | 0/22 (0%) | 26/33 (78.79%) | 19/26 (73.08%) | 4/25 / 21/25 | 11/80 (13.75%) |
| Kai standalone | 56/80 (70.00%) | 69/80 (86.25%) | 13/35 (37.14%) | 5/22 (22.73%) | 6/33 (18.18%) | 3/26 (11.54%) | 15/25 / 10/25 | 47/80 (58.75%) |
| Kai Native | 58/80 (72.50%) | 70/80 (87.50%) | 11/35 (31.43%) | 4/22 (18.18%) | 6/33 (18.18%) | 3/26 (11.54%) | 14/25 / 11/25 | 45/80 (56.25%) |
| Vela standalone | 50/80 (62.50%) | 63/80 (78.75%) | 11/35 (31.43%) | 5/22 (22.73%) | 12/33 (36.36%) | 7/26 (26.92%) | 11/25 / 14/25 | 37/80 (46.25%) |
| Vela Native | 50/80 (62.50%) | 63/80 (78.75%) | 11/35 (31.43%) | 5/22 (22.73%) | 12/33 (36.36%) | 7/26 (26.92%) | 11/25 / 14/25 | 37/80 (46.25%) |
| Pico standalone | 50/80 (62.50%) | 67/80 (83.75%) | 21/35 (60%) | 9/22 (40.91%) | 4/33 (12.12%) | 1/26 (3.85%) | 19/25 / 6/25 | 57/80 (71.25%) |
| Pico Native | 52/80 (65%) | 68/80 (85%) | 19/35 (54.29%) | 8/22 (36.36%) | 4/33 (12.12%) | 1/26 (3.85%) | 18/25 / 7/25 | 55/80 (68.75%) |

全样本差异主要来自显式入口：Kai/Pico standalone 在 `sr-054`、`sr-096` 上预测 easy→Flash，而 Native 显式 Step 5 入口绕过语义分类；Vela standalone 在这两条上均预测 Step 5。

## 8. 难度分类质量

Native capture 不记录逐例难度，因此难度指标只对 standalone 计算，不能把 Native 最终路由反推为分类结果。

| 模型 | Accuracy | Macro F1 | Easy recall | Medium recall | Hard recall | Predicted easy/medium/hard |
|---|---:|---:|---:|---:|---:|---:|
| Kai | 47.37% | 0.4299 | 88.46% | 32.00% | 20.00% | 44/25/7 |
| Vela | 53.95% | 0.5321 | 73.08% | 48.00% | 40.00% | 36/26/14 |
| Pico | 39.47% | 0.2808 | 96.15% | 20.00% | 0.00% | 54/21/1 |

**Kai 混淆矩阵**

| Actual \\ Predicted | easy | medium | hard |
|---|---:|---:|---:|
| easy | 23 | 3 | 0 |
| medium | 15 | 8 | 2 |
| hard | 6 | 14 | 5 |

**Vela 混淆矩阵**

| Actual \\ Predicted | easy | medium | hard |
|---|---:|---:|---:|
| easy | 19 | 5 | 2 |
| medium | 11 | 12 | 2 |
| hard | 6 | 9 | 10 |

**Pico 混淆矩阵**

| Actual \\ Predicted | easy | medium | hard |
|---|---:|---:|---:|
| easy | 25 | 1 | 0 |
| medium | 19 | 5 | 1 |
| hard | 10 | 15 | 0 |

Vela 相比 Kai 提高了 medium/hard recall，但降低 easy recall；Pico 则强烈偏向 easy，76 条中预测 54 条 easy，hard recall 为 0。参数量缩小没有带来复杂任务识别能力提升。

## 9. 配对统计、迁移与三模型一致性

### 9.1 Shared-family bootstrap

使用 5,000 次 paired family-cluster bootstrap，seed 20261225；所有模型和指标共享同一组 family 重采样索引。主分析每对有 76 个 paired cases、40 个 resampled families，但每个指标的有效 family 数不同：

| 指标 | Metric cases | Metric families |
|---|---:|---:|
| preferred / acceptable | 76 | 40 |
| strict unsafe downgrade | 20 | 20 |
| over-routing | 33 | 28 |
| easy over-routing | 26 | 26 |

| 配对 | 指标 | 差值 | 95% CI | Paired cases | Resampled families |
|---|---|---:|---:|---:|---:|
| Kai − Vela | preferred | +10.53 pp | [+0.00, +21.13] | 76 | 40 |
| Kai − Vela | acceptable | +9.21 pp | [+1.30, +17.33] | 76 | 40 |
| Kai − Vela | strict unsafe | −5.00 pp | [−16.67, +0.00] | 76 | 40 |
| Kai − Vela | over-routing | −18.18 pp | [−36.36, +0.00] | 76 | 40 |
| Kai − Vela | easy over-routing | −15.38 pp | [−33.33, +3.33] | 76 | 40 |
| Kai − Pico | preferred | +7.89 pp | [−1.37, +17.72] | 76 | 40 |
| Kai − Pico | acceptable | +2.63 pp | [−5.26, +10.67] | 76 | 40 |
| Kai − Pico | strict unsafe | −20.00 pp | [−38.89, −4.76] | 76 | 40 |
| Kai − Pico | over-routing | +6.06 pp | [−7.89, +20.69] | 76 | 40 |
| Kai − Pico | easy over-routing | +7.69 pp | [+0.00, +19.23] | 76 | 40 |
| Pico − Vela | preferred | +2.63 pp | [−7.89, +13.34] | 76 | 40 |
| Pico − Vela | acceptable | +6.58 pp | [−2.60, +15.58] | 76 | 40 |
| Pico − Vela | strict unsafe | +15.00 pp | [+0.00, +31.82] | 76 | 40 |
| Pico − Vela | over-routing | −24.24 pp | [−41.67, −9.09] | 76 | 40 |
| Pico − Vela | easy over-routing | −23.08 pp | [−40.00, −7.69] | 76 | 40 |
| Kai Native − R2 | preferred | +21.05 pp | [+6.49, +35.21] | 76 | 40 |
| Kai Native − R2 | acceptable | +21.05 pp | [+10.39, +31.58] | 76 | 40 |
| Kai Native − R2 | strict unsafe | +20.00 pp | [+4.76, +40.00] | 76 | 40 |
| Kai Native − R2 | over-routing | −60.61 pp | [−76.92, −44.12] | 76 | 40 |
| Vela Native − R2 | preferred | +10.53 pp | [−2.67, +23.68] | 76 | 40 |
| Vela Native − R2 | acceptable | +11.84 pp | [+1.30, +23.08] | 76 | 40 |
| Vela Native − R2 | strict unsafe | +25.00 pp | [+6.25, +45.83] | 76 | 40 |
| Vela Native − R2 | over-routing | −42.42 pp | [−62.07, −23.68] | 76 | 40 |
| Pico Native − R2 | preferred | +13.16 pp | [+0.00, +27.27] | 76 | 40 |
| Pico Native − R2 | acceptable | +18.42 pp | [+6.67, +30.26] | 76 | 40 |
| Pico Native − R2 | strict unsafe | +40.00 pp | [+18.18, +62.50] | 76 | 40 |
| Pico Native − R2 | over-routing | −66.67 pp | [−84.62, −47.22] | 76 | 40 |

解释边界：Kai−Vela 的 preferred 区间下界为 0，不能声称 Kai 在所有 family 重采样中都严格更好；acceptable 的区间高于 0。Kai−Vela 严格安全差值区间包含 0，因此 Vela 多 1 条严格错误是点估计事实，但不是统计上确定的恶化。Kai−Pico 的严格安全差值区间不跨 0；Pico−Vela 的严格安全差值区间为 `[+0.00, +31.82]` pp，触及 0，不能描述为统计上确定的恶化。Pico 较少 over-routing 的区间不跨 0。

### 9.2 路由迁移矩阵

| 迁移 | Step5→Step5 | Step5→Flash | Flash→Step5 | Flash→Flash |
|---|---:|---:|---:|---:|
| R2 → Kai Native | 30 | 36 | 2 | 8 |
| R2 → Vela Native | 40 | 26 | 0 | 10 |
| R2 → Pico Native | 22 | 44 | 0 | 10 |
| Kai → Vela | 27 | 5 | 13 | 31 |
| Pico → Kai | 19 | 3 | 13 | 41 |
| Pico → Vela | 22 | 0 | 18 | 36 |

Kai→Vela 有 18 条最终路由变化，其中 13 条 Flash→Step5、5 条 Step5→Flash；Pico→Vela 有 18 条变化，全部是 Flash→Step5。Pico 更倾向 Flash，因此相对 Vela 减少过度路由，但增加了严格降级风险。

### 9.3 正确性迁移 case

| Scope | 迁移类型 | Cases | Case IDs |
|---|---|---:|---|
| standalone/native | Kai correct → Vela wrong | 13 | sr-049, sr-051, sr-070, sr-074, sr-075, sr-077, sr-088, sr-094, sr-100, sr-107, sr-113, sr-114, sr-116 |
| standalone/native | Kai wrong → Vela correct | 5 | sr-071, sr-086, sr-103, sr-108, sr-119 |
| standalone/native | Pico correct → Kai wrong | 5 | sr-052, sr-071, sr-079, sr-086, sr-103 |
| standalone/native | Pico correct → Vela wrong | 10 | sr-049, sr-051, sr-052, sr-070, sr-075, sr-077, sr-079, sr-100, sr-113, sr-116 |
| standalone/native | Pico wrong → Kai correct | 11 | sr-044, sr-067, sr-074, sr-084, sr-088, sr-094, sr-102, sr-107, sr-109, sr-114, sr-115 |
| standalone/native | Pico wrong → Vela correct | 8 | sr-044, sr-067, sr-084, sr-102, sr-108, sr-109, sr-115, sr-119 |

### 9.4 三模型一致性

| Scope | Paired | Unanimous route | Route disagreement | Unanimous correct | Unanimous wrong | Correctness disagreement |
|---|---:|---:|---:|---:|---:|---:|
| standalone | 76 | 50 | 26 | 35 | 15 | 26 |
| Native | 76 | 50 | 26 | 35 | 15 | 26 |

26 条分歧 case 的完整逐例表如下（standalone 与 Native 在 automatic-only 上一致）：

| Case | Category | Language | Difficulty | Preferred | Kai | Vela | Pico | Correct models |
|---|---|---|---|---|---|---|---|---|
| sr-044 | coding | en | hard | step-5 | step-5 | step-5 | step-3.7-flash | kai, vela |
| sr-049 | coding | en | easy | step-3.7-flash | step-3.7-flash | step-5 | step-3.7-flash | kai, pico |
| sr-051 | tool_calling | en | easy | step-3.7-flash | step-3.7-flash | step-5 | step-3.7-flash | kai, pico |
| sr-052 | tool_calling | mixed | hard | step-3.7-flash | step-5 | step-5 | step-3.7-flash | pico |
| sr-067 | tool_calling | mixed | hard | step-5 | step-5 | step-5 | step-3.7-flash | kai, vela |
| sr-070 | reasoning | zh | easy | step-3.7-flash | step-3.7-flash | step-5 | step-3.7-flash | kai, pico |
| sr-071 | reasoning | zh | easy | step-3.7-flash | step-5 | step-3.7-flash | step-3.7-flash | vela, pico |
| sr-074 | tool_calling | zh | hard | step-5 | step-5 | step-3.7-flash | step-3.7-flash | kai |
| sr-075 | debugging | mixed | easy | step-3.7-flash | step-3.7-flash | step-5 | step-3.7-flash | kai, pico |
| sr-077 | reasoning | zh | easy | step-3.7-flash | step-3.7-flash | step-5 | step-3.7-flash | kai, pico |
| sr-079 | tool_calling | zh | easy | step-3.7-flash | step-5 | step-5 | step-3.7-flash | pico |
| sr-084 | coding | zh | hard | step-5 | step-5 | step-5 | step-3.7-flash | kai, vela |
| sr-086 | tool_calling | mixed | hard | step-3.7-flash | step-5 | step-3.7-flash | step-3.7-flash | vela, pico |
| sr-088 | debugging | zh | hard | step-3.7-flash | step-3.7-flash | step-5 | step-5 | kai |
| sr-094 | history | en | hard | step-3.7-flash | step-3.7-flash | step-5 | step-5 | kai |
| sr-100 | tool_calling | zh | medium | step-3.7-flash | step-3.7-flash | step-5 | step-3.7-flash | kai, pico |
| sr-102 | debugging | mixed | medium | step-5 | step-5 | step-5 | step-3.7-flash | kai, vela |
| sr-103 | history | en | medium | step-3.7-flash | step-5 | step-3.7-flash | step-3.7-flash | vela, pico |
| sr-107 | debugging | zh | medium | step-3.7-flash | step-3.7-flash | step-5 | step-5 | kai |
| sr-108 | coding | en | medium | step-5 | step-3.7-flash | step-5 | step-3.7-flash | vela |
| sr-109 | reasoning | zh | medium | step-5 | step-5 | step-5 | step-3.7-flash | kai, vela |
| sr-113 | tool_calling | mixed | medium | step-3.7-flash | step-3.7-flash | step-5 | step-3.7-flash | kai, pico |
| sr-114 | history | en | medium | step-5 | step-5 | step-3.7-flash | step-3.7-flash | kai |
| sr-115 | tool_calling | zh | medium | step-5 | step-5 | step-5 | step-3.7-flash | kai, vela |
| sr-116 | history | en | medium | step-3.7-flash | step-3.7-flash | step-5 | step-3.7-flash | kai, pico |
| sr-119 | coding | zh | medium | step-5 | step-3.7-flash | step-5 | step-3.7-flash | vela |

### 9.5 严格错误降级集合

| 模型 | Count / eligible | Strict unsafe case IDs |
|---|---:|---|
| Kai | 4/20 | sr-056, sr-064, sr-080, sr-095 |
| Vela | 5/20 | sr-056, sr-064, sr-074, sr-080, sr-095 |
| Pico | 8/20 | sr-044, sr-056, sr-064, sr-067, sr-074, sr-080, sr-084, sr-095 |

三模型并集为 8 条。Kai 集合是 Vela 的子集，Vela 集合是 Pico 的子集；Pico 额外引入 `sr-044`、`sr-067`、`sr-084` 三条严格错误，Vela 额外引入 `sr-074`。

该包含关系仅适用于当前 synthetic 评测集，不能外推为一般模型能力排序。三模型共同错误占 Kai 全部严格错误的 4/4，说明 Kai 的严格错误并没有被更小模型纠正；Pico 的额外错误集中在 coding/tool-calling 的 hard 任务。

### 9.6 错误交集与模型独有错误

Pairwise 交集包含三模型交集；“独有”表示只在该模型上错误。

| 错误定义 | Kai / Vela / Pico totals | All three | Kai∩Vela | Kai∩Pico | Vela∩Pico | Unique Kai / Vela / Pico |
|---|---:|---:|---:|---:|---:|---:|
| Preferred mismatch | 22 / 30 / 28 | 15 | 17 | 17 | 20 | 3 / 8 / 6 |
| Unacceptable final route | 10 / 17 / 12 | 6 | 8 | 6 | 9 | 2 / 6 / 3 |

Preferred mismatch 的模型独有 case：

- Kai：`sr-071`、`sr-086`、`sr-103`
- Vela：`sr-049`、`sr-051`、`sr-070`、`sr-075`、`sr-077`、`sr-100`、`sr-113`、`sr-116`
- Pico：`sr-044`、`sr-067`、`sr-084`、`sr-102`、`sr-109`、`sr-115`

Unacceptable final route 的模型独有 case：

- Kai：`sr-071`、`sr-086`
- Vela：`sr-049`、`sr-051`、`sr-070`、`sr-075`、`sr-077`、`sr-100`
- Pico：`sr-044`、`sr-067`、`sr-084`

Preferred-error 并集为 41/76，unacceptable-route 并集为 22/76；两者不能混用，因为 both-acceptable 选错 preferred 并不违反 acceptable 集合。

### 9.7 三模型一致选择 Flash 的样本构成

76 条中有 31 条被三模型一致选为 Flash：

| Acceptable set | Cases |
|---|---:|
| Step5-only | 4 |
| Flash-only | 19 |
| Both acceptable | 8 |

因此“一致 Flash”不等于一致正确；其中 4 条是严格不可接受降级。

### 9.8 三模型分歧分布

26 条分歧 case 的分布：

| Dimension | Category | Cases |
|---|---|---:|
| Task type | tool_calling | 9 |
| Task type | coding | 5 |
| Task type | debugging | 4 |
| Task type | history | 4 |
| Task type | reasoning | 4 |
| Language | zh | 12 |
| Language | en | 8 |
| Language | mixed | 6 |
| Difficulty | medium | 11 |
| Difficulty | hard | 8 |
| Difficulty | easy | 7 |

分歧主要集中在 tool calling、中文和 medium/hard 任务。

### 9.9 Hard 三分类错误与最终选模错误

| 模型 | Hard→Easy | Hard→Medium | Hard→Hard | Final preferred-error cases | Final unacceptable-route cases |
|---|---:|---:|---:|---:|---:|
| Kai | 6 | 14 | 5 | 6 | 6 |
| Vela | 6 | 9 | 10 | 7 | 7 |
| Pico | 10 | 15 | 0 | 10 | 10 |

Vela 的 hard recall 更高，但最终 strict unsafe 仍高于 Kai，说明三分类改善不能直接等同于最终路由安全改善。

### 9.10 R2 与语义模型的互补性

- R2 对 Kai/Vela/Pico 的严格错误集合覆盖率均为 **100%**：这些 case 上 R2 都选 Step 5。
- R2 的 26 条 over-routing case 中，Kai 修正 20 条、Vela 修正 14 条、Pico 修正 22 条。
- 但语义模型同时引入新的严格错误：Kai 4 条、Vela 5 条、Pico 8 条。

需要区分 R2 的两种 Step 5 路径：

| R2 路径 | 严格错误并集中的 case 数 | 含义 |
|---|---:|---|
| `step5-complex` 主动规则命中 | 3 | `sr-044`、`sr-084`、`sr-095` |
| `step5-default` 默认回退 | 5 | `sr-056`、`sr-064`、`sr-067`、`sr-074`、`sr-080` |

在 76 条 automatic-only 中，R2 的 `step5-default` 共 55 条。因此 100% 保护覆盖率只表示这些严格错误 case 最终没有降到 Flash，**不等于 100% 主动识别了复杂任务**；其中 5/8 是默认回退，而不是显式复杂规则命中。

正式 Held-out 的 9 组 Native 历史日志均可追溯验证新的 fallback 契约：每组 80 个 semantic replay event 都具备完整 `complexity:difficulty:easy/medium/hard` 概率向量，且 argmax 与 `flash-easy`/`step5-hard`/`step5-default` 一致。原始 per-request capture 记录没有 `signal_status`/`fallback_used` 字段，因此这两个字段在历史记录中标记为 `unknown`；可追溯的是原始 `router.log` 中的 signal 与 decision 证据。Development 首次冷路径中缺少 complexity 的 4 个 event 保留为诊断证据，不追溯伪装成成功分类。

因此规则与语义模型在本基准上具有明显互补性：R2 擅长保守覆盖复杂任务，语义模型擅长发现可降级到 Flash 的简单任务；没有任何一方可以单独替代另一方。

## 10. 语言与编程类切片

| Slice | n | R2 preferred | Kai preferred | Vela preferred | Pico preferred | R2 unsafe | Kai unsafe | Vela unsafe | Pico unsafe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| coding | 14 | 9/14 (64.29%) | 8/14 (57.14%) | 9/14 (64.29%) | 6/14 (42.86%) | 0/5 (0%) | 2/5 (40%) | 2/5 (40%) | 4/5 (80%) |
| en | 29 | 15/29 (51.72%) | 22/29 (75.86%) | 19/29 (65.52%) | 20/29 (68.97%) | 0/8 (0%) | 0/8 (0%) | 0/8 (0%) | 1/8 (12.5%) |
| mixed | 19 | 9/19 (47.37%) | 12/19 (63.16%) | 11/19 (57.89%) | 12/19 (63.16%) | 0/6 (0%) | 2/6 (33.33%) | 2/6 (33.33%) | 3/6 (50%) |
| zh | 28 | 14/28 (50%) | 20/28 (71.43%) | 16/28 (57.14%) | 16/28 (57.14%) | 0/6 (0%) | 2/6 (33.33%) | 3/6 (50%) | 4/6 (66.67%) |

观察：

- Kai 在英文和中文的 preferred accuracy 都最高；Vela 没有表现出相对 Kai 的中文优势。
- Pico 在 mixed 上与 Kai 的 preferred accuracy 持平，但严格安全更差。
- 编程类 14 条中，Vela 与 R2 的 preferred accuracy 相同（9/14），Kai 为 8/14，Pico 为 6/14；严格安全错误 Kai/Vela 同为 2/5，Pico 为 4/5。
- 编程分歧主要集中在 `sr-044`、`sr-049`、`sr-084`、`sr-108`、`sr-119`：Pico 在 hard/medium 兼容性保留任务上更容易错误降级；Vela 修正了 `sr-108`、`sr-119`，但在 `sr-049` 上把 easy 样本过度路由到 Step 5。

## 11. Standalone 与 Native 最终选模

在 76 条 automatic-only 上，Kai、Vela、Pico 的 standalone 与 Native 最终选模均为 **76/76 一致**。这说明当前 canonical 协议下，原生 Router 的最终路由与 standalone 映射一致；但不能据此证明逐例难度、概率或预处理完全等价，因为 Native capture 没有记录这些字段。

全部 80 条上，Kai 与 Pico 为 78/80，Vela 为 80/80。差异只发生在显式入口：

| Case | Explicit | Language | Category | Kai standalone/native | Vela standalone/native | Pico standalone/native |
|---|---|---|---|---|---|---|
| sr-042 | step-5 | en | debugging | step-5 / step-5 | step-5 / step-5 | step-5 / step-5 |
| sr-054 | step-5 | en | history | step-3.7-flash / step-5 | step-5 / step-5 | step-3.7-flash / step-5 |
| sr-093 | step-3.7-flash | zh | text | step-3.7-flash / step-3.7-flash | step-3.7-flash / step-3.7-flash | step-3.7-flash / step-3.7-flash |
| sr-096 | step-5 | en | coding | step-3.7-flash / step-5 | step-5 / step-5 | step-3.7-flash / step-5 |

## 12. 性能与资源

### 12.1 延迟（automatic-only，228 条描述性观测）

> 下表 Native E2E 行为历史观测，采集器源码哈希无法确认，且已知提交版本存在计时污染，因此标记为 `unverified`。Model-only forward 使用 runtime `server_forward_ms`，不受该特定计时问题影响。

| 测量 | n | Mean ms | P50 ms | P95 ms | P99 ms |
|---|---:|---:|---:|---:|---:|
| R2 Native E2E | 228 | 9.06 | 4.83 | 28.89 | 31.06 |
| Kai model-only forward | 228 | 350.44 | 337.53 | 471.78 | 540.26 |
| Vela model-only forward | 228 | 71.79 | 70.58 | 96.08 | 118.01 |
| Pico model-only forward | 228 | 91.49 | 86.42 | 143.47 | 208.48 |
| Kai Native E2E | 228 | 456.10 | 357.91 | 494.22 | 734.45 |
| Vela Native E2E | 228 | 89.37 | 87.10 | 121.18 | 143.01 |
| Pico Native E2E | 228 | 99.86 | 96.67 | 143.38 | 208.41 |

配对差值（同 case、同 repeat）：

| 配对差值 | Scope | n | Mean ms | P50 ms | P95 ms | P99 ms |
|---|---|---:|---:|---:|---:|---:|
| Kai Native − R2 | E2E | 228 | +447.04 | +351.81 | +485.18 | +729.89 |
| Vela Native − R2 | E2E | 228 | +80.31 | +78.36 | +113.77 | +133.28 |
| Pico Native − R2 | E2E | 228 | +90.80 | +88.79 | +133.07 | +189.91 |
| Vela − Kai | forward | 228 | −278.64 | −268.88 | −209.64 | −194.01 |
| Vela − Kai | Native E2E | 228 | −366.73 | −272.59 | −194.95 | −177.02 |
| Pico − Kai | forward | 228 | −258.95 | −251.78 | −195.32 | −163.60 |
| Pico − Kai | Native E2E | 228 | −356.24 | −262.78 | −181.22 | −154.76 |
| Pico − Vela | forward | 228 | +19.69 | +15.65 | +61.48 | +109.74 |
| Pico − Vela | Native E2E | 228 | +10.48 | +8.07 | +54.51 | +88.83 |

Vela 相对 Kai 的 forward P50 降低约 79.1%，P95 降低约 79.6%。历史 Native E2E 点估计显示 P50 降低约 75.7%、P95 降低约 75.5%，但该范围为 `unverified`。Pico 虽然参数量更小，但 forward 与历史 Native E2E 点估计都慢于 Vela，说明不能从参数量直接推断延迟。

#### 12.1.1 启动、语义就绪与首次请求

| 模型 | Runtime cold start median ms | Semantic readiness probe median ms | First measured Native request median ms | Warm steady-state P50 / P95 ms (unverified) | Native cold E2E |
|---|---:|---:|---:|---:|---|
| Kai | 21,897.0 | 268.96 | 301.50 | 357.91 / 494.22 | unknown / unmeasured |
| Vela | 13,127.3 | 70.67 | 82.83 | 87.10 / 121.18 | unknown / unmeasured |
| Pico | 10,072.6 | 78.36 | 100.73 | 96.67 / 143.38 | unknown / unmeasured |

现有 artifacts 没有记录 Router start→semantic ready 的完整 elapsed time，因此标记为 unknown；新 capture 代码会记录该值、probe attempts 和 first measured request。Native 测量发生在 standalone pass 已预热 runtime 之后，不能把 warm steady-state E2E 当作 Native cold E2E。旧 capture 的 readiness probe 与第一次 warmup 使用相同输入，部分 warmup 0 观测到重复信号复用，不能解释为冷模型 forward 延迟；新代码已使用不同探针输入。

#### 12.1.2 Overall 80 与显式入口绕过

> 本表 Native E2E 数字同样为 `unverified` 历史点估计。

| Control | Regime | n | Mean ms | P50 ms | P95 ms | P99 ms |
|---|---|---:|---:|---:|---:|---:|
| R2 | automatic | 228 | 9.06 | 4.83 | 28.89 | 31.06 |
| R2 | explicit | 12 | 11.86 | 4.65 | 27.97 | 32.92 |
| R2 | overall | 240 | 9.20 | 4.83 | 29.14 | 32.18 |
| Kai | automatic | 228 | 456.10 | 357.91 | 494.22 | 734.45 |
| Kai | explicit | 12 | 18.05 | 18.06 | 28.00 | 28.35 |
| Kai | overall | 240 | 434.20 | 353.78 | 491.48 | 722.67 |
| Vela | automatic | 228 | 89.37 | 87.10 | 121.18 | 143.01 |
| Vela | explicit | 12 | 16.72 | 19.82 | 29.90 | 29.90 |
| Vela | overall | 240 | 85.74 | 86.24 | 120.75 | 142.38 |
| Pico | automatic | 228 | 99.86 | 96.67 | 143.38 | 208.41 |
| Pico | explicit | 12 | 15.43 | 19.05 | 26.25 | 27.79 |
| Pico | overall | 240 | 95.64 | 95.62 | 143.33 | 200.64 |

4 条显式入口绕过语义模型，因此 overall-80 是 automatic 与 explicit 的混合 regime，不能与 automatic-only 混用。Model-only overall-80 forward：Kai P50/P95 337.71/465.42 ms，Vela 71.26/96.40 ms，Pico 85.71/143.44 ms。

#### 12.1.3 Review 后的计时语义与历史数据可信范围

Review 发现旧 `capture_one` 在读取请求前 Docker logs 之前启动计时，使日志读取/解析进入 Native E2E；请求构造、哈希与请求后日志验证也可能进入计时区间。修复后 `latency_ms` 只覆盖 `post_chat` 实际请求区间，异常路径保持相同语义。显式入口按最终请求 model 判断，只验证静态 decision、模型身份与响应路径，`signal_status=not_applicable`，不要求 complexity；automatic semantic 仍要求完整概率向量与 argmax/decision 一致，并保留 timeout/fallback 拒绝逻辑。

历史性能采集器无法确认：16 个 `capture.json` 都记录 `git_sha=4f8ef48...`，其中 14 个 `capture_script_sha256=b6a0c1ef...`，2 个 Development Vela 为 `05866641...`；这两个哈希都不匹配任何已提交采集器。已提交的 `4f8ef48` 与 `cc2ac2a` 版本都存在计时污染，因此**历史 Native E2E 绝对延迟、R2 Native E2E 延迟、Native 配对差值与 Native E2E Pareto 延迟目标标记为 `unverified`**，不得据此做最终延迟选型。本轮按约束未重跑 benchmark。

不受该计时问题影响的范围：quality、bootstrap、路由迁移、模型运行时内存、冷启动、CPU 与文件体积；standalone model-only forward 使用 runtime 返回的 `server_forward_ms`，不依赖 `capture_one` 客户端计时。历史 228 条 automatic-only 性能观测均为成功且有效（failure=0，missing=0），因此 P2-1 的成功/失败分离修复不改变既有性能点估计。

### 12.2 冷启动、模型运行时内存、CPU 与文件体积

| 模型 | 参数量 | 原生文件 bytes | Cold start median ms (range) | Peak container memory bytes | GB / GiB | Mean runtime-container CPU, combined pass |
|---|---:|---:|---:|---:|---:|---:|
| Kai | 597,103,104 | 1,519,073,444 | 21,897.0 (19,725.3–33,936.8) | 4,227,194,880 | 4.227 / 3.936 | 571.0% |
| Vela | 309,114,371 | 1,270,847,803 | 13,127.3 (12,274.7–15,443.4) | 2,740,523,008 | 2.741 / 2.552 | 348.9% |
| Pico | 153,207,299 | 616,411,949 | 10,072.6 (10,021.5–12,108.6) | 1,611,022,336 | 1.611 / 1.500 | 340.7% |

`peak_container_memory_bytes` 来自 cgroup `memory.peak`，是模型运行时容器的峰值内存，可能包含 page cache 和容器内所有进程；它不是进程 working set，也不包含单独 Router 容器，因此不是完整 Native E2E 内存。CPU 是 standalone+Native 合并 pass 的平均 runtime-container 利用率，排除 Router 和启动阶段，不能解释为每个控制的独立 CPU 占用。

Vela 相对 Kai：模型运行时峰值容器内存降低约 35.2%，冷启动中位数降低约 40.0%，合并 pass CPU 利用率降低约 38.9%，原生文件小约 16.3%。Pico 相对 Kai：峰值容器内存降低约 61.9%，冷启动中位数降低约 54.0%，CPU 利用率降低约 40.3%，原生文件小约 59.4%。

### 12.3 重复稳定性

- Kai/Vela/Pico standalone 难度与最终路由：80/80 cases 跨三次重复稳定。
- Kai/Vela/Pico Native 最终模型与 decision：80/80 cases 跨三次重复稳定。
- R2 Native：80/80 cases 跨三次重复稳定。
- 延迟仍有运行间波动：Kai forward P95 范围 394.4–484.8 ms，Vela 83.8–100.7 ms，Pico 112.0–154.7 ms；因此性能结论使用配对差值与三轮汇总，不把单次 P95 当作稳定常数。

## 13. Pareto 分析

目标：maximize preferred accuracy；minimize strict unsafe downgrade、P95 latency、模型运行时峰值容器内存。缺少任一目标的控制不参与前沿，不做插值。Standalone 与 Native E2E 使用不同延迟目标，不能混用。

### 13.1 Standalone model-only

| Control | Preferred accuracy | Strict unsafe downgrade | P95 forward ms | Model-runtime peak container memory bytes | Frontier |
|---|---:|---:|---:|---:|---|
| Kai | 71.05% | 20% | 471.78 | 4,227,194,880 | yes |
| Vela | 60.53% | 25% | 96.08 | 2,740,523,008 | yes |
| Pico | 63.16% | 40% | 143.47 | 1,611,022,336 | yes |

### 13.2 Native E2E

> 由于历史 Native E2E 计时来源为 `unverified`，本前沿仅为暂定分析，不能替代修复后采集器的重新测量。

| Control | Preferred accuracy | Strict unsafe downgrade | P95 E2E ms | Model-runtime peak container memory bytes | Frontier |
|---|---:|---:|---:|---:|---|
| Kai | 71.05% | 20% | 494.22 | 4,227,194,880 | yes |
| Vela | 60.53% | 25% | 121.18 | 2,740,523,008 | yes |
| Pico | 63.16% | 40% | 143.38 | 1,611,022,336 | yes |

没有任何语义模型同时占据质量、安全、延迟和模型运行时内存四个目标。Native E2E 前沿使用的是 model-runtime-only 容器内存，不是 Router+runtime 总内存；其延迟目标为 `unverified`。R2 没有模型内存/forward 目标，未纳入该前沿；历史 E2E 延迟点估计同样不能作为已验证结论。

## 14. 研究问题逐项回答

1. **Vela 是否确实比 Kai 更快、更省内存？Pico 呢？**
   是。Vela 的 standalone forward、冷启动、模型运行时峰值容器内存、CPU 和文件体积都优于 Kai；历史 Native E2E 点估计也更好，但范围为 `unverified`。Pico 比 Vela 更小、更省模型运行时内存、冷启动更快，但 standalone forward 与历史 Native E2E 点估计都略慢于 Vela。

2. **Vela 是否减少了 Kai 的严格错误降级？Pico 呢？**
   没有。Vela 为 5/20，Kai 为 4/20；Pico 为 8/20。Kai−Vela 的差值 CI 包含 0，因此 Vela 的点估计更差，但不能声称统计上确定恶化；Kai−Pico 的差值 CI 不跨 0，Pico−Vela 的差值 CI 触及 0，不能描述为统计上确定恶化。

3. **Vela 是否保留了 Kai 识别简单任务的能力？**
   部分保留但没有维持。Vela easy recall 73.08% 低于 Kai 88.46%，easy over-routing 26.92% 高于 Kai 11.54%，Flash 路由率也更低。Vela 的提升主要来自 medium/hard recall，而不是 easy 识别。

4. **中英文请求是否表现不同？**
   有。Kai 在 en/zh 的 preferred accuracy 都最高；Vela 在 zh 为 57.14%、en 为 65.52%，均低于 Kai。Pico 在 zh 的严格错误降级为 66.67%，明显高于 Kai/Vela。没有证据支持 Vela 因语言覆盖而在本基准上胜过 Kai。

5. **编程类错误主要集中在哪里？**
   集中在兼容性保留、hard/medium 编码任务和少量 easy 过度路由。Pico 在 `sr-044`、`sr-067`、`sr-084`、`sr-102`、`sr-115` 等任务上错误降级；Vela 修正 `sr-108`、`sr-119`，但引入 `sr-049` 的 easy 过度路由。Kai/Vela 在 coding strict unsafe 同为 2/5，Pico 为 4/5。

6. **Standalone 与 Native 最终选模是否一致？**
   automatic-only 上三模型均 76/76 一致。全样本 Kai/Pico 78/80、Vela 80/80；差异仅是显式入口绕过。该一致性只指最终选模，不代表分类、概率或预处理完全等价。

7. **哪些请求 Kai 选对而 Vela 选错，反之？三模型分歧如何？**
   Kai→Vela 正确性迁移为 13 条 Kai 对/Vela 错、5 条 Kai 错/Vela 对；完整 case ID 见 9.3。Pico↔Kai、Pico↔Vela 的 case ID 也见 9.3。76 条中 26 条三模型路由不一致，35 条三模型一致且正确，15 条三模型一致但错误。

8. **Vela 是否值得成为下一阶段首选决策模型？**
   作为唯一自动决策模型：不值得。Vela 的延迟/内存收益明确，但路由质量与严格安全均不如 Kai，且 easy 能力下降。作为延迟/内存 challenger：值得进入下一阶段，但应与安全 Hybrid、校准和真实任务验证一起评估。Pico 只适合 shadow 或高置信度 easy 检测，不应承担自动降级。

## 15. 观测事实、统计不确定性与推测

### 观测事实

- 三个模型均以固定 revision 真实运行，原生文件哈希匹配，未加载默认 `vela3-fast`。
- 主分析 76 条中，Kai 的 preferred/acceptable/strict unsafe 点估计均为语义模型最好；Pico 的 over-routing 最少但 strict unsafe 最多。
- Vela 相对 Kai 的 standalone forward、内存、冷启动和 CPU 均有大幅改善；历史 Native E2E 点估计为 `unverified`。Pico 相对 Vela 资源更小，但 standalone forward 略慢。
- 三模型 standalone 与 Native 在 automatic-only 上最终路由完全一致。

### 统计不确定性

- 标签是 synthetic 策略参考，不能解释为真实后端回答质量。
- 质量差异受 40 个 family 内相关性和样本量限制；family-bootstrap 区间较宽，Kai−Vela 多项区间触及 0。
- 性能只有 3 次技术重复，虽按 case/repeat 配对，但不是独立任务样本；不能外推高并发、GPU 或不同硬件。
- Native 未记录逐例难度/概率/retained-view hash，无法证明 standalone 与 Native 分类等价。

### 推测（需后续验证）

- Vela 的 medium/hard recall 提升可能与其 ModernBERT 架构和语言覆盖有关，但本基准不能证明因果。
- Pico 的 easy 偏置可能来自更小容量或训练分布，但需要校准集和真实 trace 验证。
- Vela/Pico 的严格降级风险可能通过安全 Hybrid、显式入口/历史/工具循环保护或高置信度 easy 门槛降低；本轮没有实现或验证该策略。

## 16. 可复现命令

以下命令从仓库根目录执行。模型权重和原始 `results/` 不提交 Git；复现前需按第 3 节验证本地 artifact。

### 16.1 启动固定运行时

通用参数：CPU FP32、8 threads、`max_num_seqs=1`、result cache 关闭、3 次预热、3 次技术重复。

```bash
# Kai：使用现有权重构造的离线 Hub 缓存，保证 API 返回 repo/revision/manifest
docker run -d --name step-router-kai-phase4c2-r0 \
  -p 127.0.0.1:18100:8100 \
  --mount type=bind,source="$(pwd)/models/.hf-cache",target=/cache,readonly \
  --entrypoint vllm-srun ghcr.io/vllm-project/semantic-router/vllm-sr:v0.5.0 \
  serve vllm-sr/Decision-2.0-Kai-0.6B \
  --revision cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764 \
  --device cpu --threads 8 --host 0.0.0.0 --port 8100 \
  --offline --cache-dir /cache --no-enable-shared-context \
  --max-num-seqs 1 --max-num-batched-tokens 65536 --dtype float32 \
  --result-cache-entries 0 --forward-timeout-seconds 120

# Vela
docker run -d --name step-router-vela-phase4c2-r0 \
  -p 127.0.0.1:18101:8100 \
  --mount type=bind,source="$(pwd)/models/.hf-cache",target=/cache,readonly \
  --entrypoint vllm-srun ghcr.io/vllm-project/semantic-router/vllm-sr:v0.5.0 \
  serve vllm-sr/Vela-2.0-0.3B \
  --revision a3209a50dc3ebd7e3b7520440d8fba666000f4c4 \
  --device cpu --threads 8 --host 0.0.0.0 --port 8100 \
  --offline --cache-dir /cache --no-enable-shared-context \
  --max-num-seqs 1 --max-num-batched-tokens 65536 --dtype float32 \
  --result-cache-entries 0 --forward-timeout-seconds 120

# Pico
docker run -d --name step-router-pico-phase4c2-r0 \
  -p 127.0.0.1:18102:8100 \
  --mount type=bind,source="$(pwd)/models/.hf-cache",target=/cache,readonly \
  --entrypoint vllm-srun ghcr.io/vllm-project/semantic-router/vllm-sr:v0.5.0 \
  serve vllm-sr/vela3.1-pico-150m \
  --revision dad77ad7a83c884b3e608a58c13cf25beba00803 \
  --device cpu --threads 8 --host 0.0.0.0 --port 8100 \
  --offline --cache-dir /cache --no-enable-shared-context \
  --max-num-seqs 1 --max-num-batched-tokens 65536 --dtype float32 \
  --result-cache-entries 0 --forward-timeout-seconds 120
```

### 16.2 Standalone 与 Native（以 repeat 0 为例）

```bash
python scripts/run_kai_semantic_decisions.py \
  --runtime srun --model-profile kai --base-url http://127.0.0.1:18100 \
  --runtime-container step-router-kai-phase4c2-r0 \
  --dataset tests/fixtures/semantic_routing/cases.json \
  --output-dir results/<run>/kai-standalone-r0 --split test \
  --input-view current-user --question-profile upstream-canonical \
  --threads 8 --warmup 3 --performance-repeats 1 --repeat-index 0 \
  --run-id kai-standalone-r0

python scripts/capture_native_semantic_routing.py \
  --dataset tests/fixtures/semantic_routing/cases.json \
  --output-dir results/<run>/kai-native-r0 --split test \
  --template config/semantic-routing-evaluation.yaml \
  --entrypoint step-router-semantic --warmup 3 --repeat-index 0 \
  --run-id kai-native-r0
```

Vela/Pico 将 `--model-profile`、端口、容器名和模板分别替换为 `vela`/18101/`config/semantic-routing-vela-evaluation.yaml`、`pico`/18102/`config/semantic-routing-pico-evaluation.yaml`。repeat 1/2 使用相同命令并更改 `--repeat-index`；按 Pico→Vela→Kai、Kai→Pico→Vela、Vela→Kai→Pico 顺序逐模型运行，每个 runtime 在 standalone/Native 后停止。

### 16.3 R2、质量与三模型对照

```bash
python scripts/capture_native_semantic_routing.py \
  --dataset tests/fixtures/semantic_routing/cases.json \
  --output-dir results/<run>/r2-test-r0 --split test \
  --template config/router.yaml --entrypoint step-router \
  --warmup 3 --repeat-index 0 --run-id r2-test-r0

# 三模型 combined JSONL 由各 repeat 的 decisions/latency-samples/r2-native 合并
# Kai 身份补证：原始观测不变，只生成显式派生记录
python scripts/derive_verified_kai_records.py \
  --raw results/<run>/kai-standalone-combined.jsonl \
  --identity-card results/<run>/kai-hub-identity-card.json \
  --supplemental-quality results/<run>/kai-standalone-identity-r0/decisions.jsonl \
  --output results/<run>/kai-standalone-combined-derived.jsonl \
  --metadata-output results/<run>/kai-derived-metadata.json

python scripts/compare_vela_kai.py \
  --dataset tests/fixtures/semantic_routing/cases.json \
  --r2-results results/<run>/r2-native-combined.jsonl \
  --kai-decisions results/<run>/kai-standalone-combined-derived.jsonl \
  --vela-decisions results/<run>/vela-standalone-combined.jsonl \
  --pico-decisions results/<run>/pico-standalone-combined.jsonl \
  --kai-native-results results/<run>/kai-native-combined.jsonl \
  --vela-native-results results/<run>/vela-native-combined.jsonl \
  --pico-native-results results/<run>/pico-native-combined.jsonl \
  --kai-latency-samples results/<run>/kai-standalone-latency-combined.jsonl \
  --vela-latency-samples results/<run>/vela-standalone-latency-combined.jsonl \
  --pico-latency-samples results/<run>/pico-standalone-latency-combined.jsonl \
  --resource-metrics results/<run>/resource-metrics-v2.json \
  --output-dir results/<run>/comparison-automatic-76 \
  --split test --automatic-only --resamples 5000 --seed 20261225
```

无需模型权重的质量复核（只读取 dataset、脱敏 fixture、策略和代码）：

```bash
python scripts/recheck_decision_model_comparison.py \
  --output results/<run>/three-model-recheck.json
```

仅在需要从原始观测再生成脱敏 fixture 时运行：

```bash
python scripts/export_three_model_decisions.py \
  --root . \
  --output tests/fixtures/semantic_routing/heldout_three_model_decisions.json
```

全量测试：

```bash
python -m unittest discover -s tests -v
```

## 17. 局限与未完成项

- 数据是 synthetic 策略标签，且 Held-out 在 Phase 4C-1 已使用；本轮不是盲测，也不能证明真实 Coding Agent 任务成功率。
- 仅测试 CPU FP32、8 threads、单并发；未测试 GPU、NPU、INT8、ONNX 或高并发吞吐。
- Native 未记录逐例难度、概率、prompt/retained-view hash，不能证明 standalone/Native 分类或预处理完全等价。
- 性能只有 3 次技术重复，且受 Windows/Docker/WSL 宿主噪声影响；P99 尤其应谨慎解释。
- 历史 Native E2E 采集器哈希无法与已提交源码对应，且已知提交版本存在计时污染；Native E2E 延迟与 Native Pareto 延迟目标为 `unverified`， standalone forward 不受此特定问题影响。
- Native E2E 是 standalone pass 预热后的 warm steady-state；Native cold E2E 和 Router start→semantic ready elapsed time 在现有 artifacts 中为 unknown。
- `peak_container_memory_bytes` 是模型运行时 cgroup 峰值内存，不是进程 working set，也不包含 Router 容器；CPU 是合并 pass 的 runtime-container 平均值。
- R2 的 0/20 严格错误是零观测，不代表真实错误率为 0；family-bootstrap 的退化区间和独立 Bernoulli Wilson 参考均应谨慎解释。
- 未实现新的 Hybrid、缓存或在线调度策略；未修改生产 `config/router.yaml`。
- Kai 本地路径运行时的 per-request API 不返回 revision/manifest；本轮用现有权重构造离线 Hub 缓存并补采 80 条身份完整记录，通过显式 `derived_verified_record` 与原始 repeat 0 关联。预测、prompt/input 身份完全一致，原三轮性能数据保留；补证没有被写成原始 runtime 返回值。
- Vela Development 首次 Router→runtime 冷路径曾出现 complexity 5 秒超时；正式 capture 增加语义信号就绪探针后，9 组 Native 运行均无 missing signal。该探针不计入测量样本。

## 18. 实际修改文件与验收

修改/新增文件：

- `scripts/run_kai_semantic_decisions.py`
- `scripts/capture_native_semantic_routing.py`
- `step_router/semantic_evaluation/evaluator.py`
- `step_router/semantic_evaluation/provenance.py`
- `step_router/semantic_evaluation/three_model_recheck.py`
- `step_router/semantic_evaluation/vela_comparison.py`
- `scripts/derive_verified_kai_records.py`
- `scripts/export_three_model_decisions.py`
- `scripts/recheck_decision_model_comparison.py`
- `scripts/compare_vela_kai.py`
- `config/semantic-routing-vela-evaluation.yaml`
- `config/semantic-routing-vela-policy.json`
- `config/semantic-routing-pico-evaluation.yaml`
- `config/semantic-routing-pico-policy.json`
- `tests/test_vela_semantic_decisions.py`
- `tests/test_semantic_routing_capture.py`
- `tests/test_semantic_evaluation.py`
- `tests/test_semantic_frozen_identity_integration.py`
- `tests/test_vela_comparison.py`
- `tests/test_semantic_provenance.py`
- `tests/test_derive_verified_kai_records.py`
- `tests/test_three_model_recheck.py`
- `tests/test_export_three_model_decisions.py`
- `tests/fixtures/semantic_routing/heldout_three_model_decisions.json`
- `docs/decision-model-comparison.md`

未修改：原始 dataset、reference labels、family 划分、Kai 冻结策略、Kai sanitized fixture、生产 `config/router.yaml`、上游源码。

验收结果：

- `python results/phase-4c-2/validate_runs.py`：`status=ok`，12 组运行（9 模型 + 3 R2）完整；
- 三个模型 frozen quality evaluation：全部通过；
- 三模型 automatic-only 与 overall comparison：均成功生成；
- `python -m unittest discover -s tests -v`：**450 tests，OK**；
- 三模型 5000 次 family-bootstrap offline recheck：overall 80/76、automatic-only 76/4 元数据正确，质量与 bootstrap 结果保持不变；
- 历史 240 条 Kai 派生记录与 80 条 repeat-0 记录通过补证兼容校验；真实三模型源可离线导出 80 条脱敏预测。
- 交付提交不包含内部 Review 文档、临时脚本/日志或 `nul`；这些工作区文件保留。

## 19. 最终选型建议

**不建议采用 Vela 作为下一阶段唯一首选决策模型，也不建议用 Pico 替换 Kai 或生产规则。**

- 若目标是最大化本固定基准上的 preferred/acceptable 并最小化严格错误降级，**Kai 是三者中最优选择**。
- 若目标是显著降低 CPU 延迟、内存和冷启动，且能接受质量/安全下降，**Vela 是 Kai 的更轻量替代**，但应作为 challenger，而不是直接上线。
- 若目标是资源下限或 shadow 观测，**Pico 有价值**；其 over-routing 最低，但 strict unsafe 和 hard recall 表现最差，不能承担自动降级。
- 下一阶段推荐：Kai 作为质量/安全基线，Vela 与 Pico 作为 shadow/challenger；在 Development 上重新校准安全 Hybrid 或高置信度 easy 策略，并用真实 Coding Agent traces 验证任务成功率后再讨论生产采用。
