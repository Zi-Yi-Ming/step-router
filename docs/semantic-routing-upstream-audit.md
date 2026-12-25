# Semantic Router v0.5.0 与 Decision-2.0-Kai-0.6B 上游审计

- 审计日期：2026-12-25
- 上游固定提交：`c7973f0a23e0bab9ba5ffef0c42abe9035ce89eb`（下文简称 `SR`）
- 项目：Step Router 仓库，分支 `feat/semantic-decision-evaluation`
- 方法：只读检查本地 upstream（工作区 HEAD 为 `c0f9cd78f2b98a755d35aed97d2bb61c5aa4eadf`，有无关用户改动；所有上游证据均用 `git show SR:<path>` 读取固定提交），并查询 Hugging Face 官方模型卡、API 与原始配置/清单。
- 限制：未下载模型权重，未启动 Docker、Router 或模型，未执行实时推理、完整测试或部署。下文“可用”仅指静态代码/元数据兼容，不代表实测质量或性能。

## 结论摘要

1. **`vllm-sr/Decision-2.0-Kai-0.6B@cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764` 在 v0.5.0 中可用**：它被内置 `decision2` registry 精确 pin 定，Router 可通过 `provider: model_runtime` 启动并监督内置 `vllm-srun`，不需要额外 Python 服务；HF Transformers 路径需要 `trust_remote_code=True`，但 Router 原生路径不导入模型包代码。
2. **Kai 不是复杂度专用模型**。v0.5.0 的 `complexity` 已从 v0.4 的 embedding 示例库/相似度边距改为 System One 的 canonical `choice` 问题：“How difficult is this request to answer well?”，选项 `easy/medium/hard`。所有内置模型族对该问题都是 **zero-shot**，没有 complexity 专用训练适配器或校准阈值。
3. **Kai 的中文能力没有模型卡级证据**：Kai 卡只给英文说明和通用评测；其 Qwen3-0.6B-Base 底座训练覆盖 119 种语言，不能直接当作 Kai 的中文路由质量证据。
4. **存在更轻、且语言证据更合适的原生候选**：`Vela-2.0-0.3B` 原生下载约 1.27 GB（Kai 约 1.52 GB），明确列出 `zh/en` 等 17 种语言，支持 `choice/noul/score/set/span`，且有 CPU/CUDA/ROCm/NPU 验证；`vela3.1-pico-150m` 原生下载约 616 MB，是资源下限最低的原生候选，但不支持 `score`。没有证据表明任何一个在“复杂度”任务上必然更准，必须同集 A/B。
5. **推荐路径**：保留当前 v0.5.0 生产模板不变，新增独立实验 entrypoint/recipe，显式绑定 Kai（或 Vela 2.0 0.3B）到 `complexity`；不要依赖默认 `primary`。否则默认 `primary=vela3-fast`（1.52B loaded、约 6.1 GB 权重、12 GiB 下限）可能被意外加载。

## 七个问题的直接答复

### 1. complexity 读取哪些消息？

**正常路径只读当前 user turn 的路由文本**：不读 system/developer prompt、不读历史 user/assistant turn、不读 tool result。`ComplexityRule` 没有 `input` 字段，编译时只继承 preset 的空 `Input`；application signal 的 `reading.request` 来自 `systemOneQuestionText`。见 `SR:src/semantic-router/pkg/config/application_signal.go:184-193`、`application_compile.go:179-183,205-219`、`src/semantic-router/pkg/presets/catalog.go:121-128`、`src/semantic-router/pkg/classification/classifier_signal_dispatch.go:68-102`。

两个边界要注意：

- 文本先经过 `global.router.routing_input` 的 skip/strip 规则；System One/application signal 使用未压缩的路由文本，不受 `compress.signals` 压缩（`classifier_signal_context.go:140-150`）。
- 若当前 user 文本为空，通用信号准备会回退到拼接的 non-user messages（`src/semantic-router/pkg/extproc/req_filter_classification_signal.go:85-88`）。因此不能把“system/tool 永远不读”用于空 user 文本的异常信封；正常 coding agent 请求不应依赖该回退。

### 2. 上下文截断与长上下文行为

complexity 是 routing question，不走 guard 的全文窗口扫描，而是读取 **head + tail 的有界视图**：

- `model_runtime` 默认 `routing_view.max_tokens=8192`、`head_share=0.25`；`systemone` 默认 4096/0.25（`SR:src/semantic-router/pkg/config/model_routing_view.go:8-42,82-98`）。
- 实现先把配置 token 预算乘 4 bytes，再以“模型 question 上限减 1024 reserve、每 byte 至多 1 token”封顶；超出后保留 25% head、其余 tail，并插入 `[... N tokens omitted ...]`（`classifier_signal_routing_view.go:12-58,82-150`）。
- Kai 包上限为 8192 tokens，因此其实际视图上限约 **7168 bytes**，不是 8192 tokens 的正文；中文/英文密度不同，保留 token 数也不同。`max_model_len` 只能继续降低 Kai 上限，不能抬高（`SR:src/semantic-router/pkg/config/model_deployments.go:41-44`）。
- 复杂度规则没有 `coverage: full` 作者字段；不要假设长 prompt 被完整读取。需要审计 `router_view_hash`、实际保留 bytes/tokens 与 `truncated` 标记。

### 3. 是否每个请求都调用决策模型？

**条件满足时是**：只要该 entrypoint 对应的 reachable recipe 有任何决策直接或通过 projection 使用 `complexity`，且请求有可读文本，每个这样的请求都会问 complexity；不会因为 keyword/conversation/context 已命中而跳过。未使用的 signal type 不会运行（`SR:src/semantic-router/pkg/config/routing_signal_usage.go:40-67`、`src/semantic-router/pkg/classification/classifier_signal_dispatch.go:120-170`、`classifier_signal_context.go:127-183`）。

同一 deployment、同一 state 的多个 complexity 规则共享一个 canonical question/call；不同 deployment 则分别调用（`classifier_signal_application.go:18-47`、`classifier_signal_systemone.go:326-367,698-737`）。

### 4. 命中规则能否跳过 inference？priority 影响成本吗？

**不能跳过；priority 不降低决策模型调用成本。** 请求路径先 `evaluateSignalsForDecision(...)`，再 `runDecisionEngine(...)`；所有已使用的 signal 在决策匹配前完成（`SR:src/semantic-router/pkg/extproc/req_filter_classification.go:32-65`、`req_filter_classification_runtime.go:26-95`）。决策引擎随后遍历全部决策，按 priority/confidence 选胜者（`src/semantic-router/pkg/decision/engine.go:211-271`、`selection.go:91-124`）。

因此 hybrid 中即使高优先级 keyword 保护规则命中，Kai 仍会被调用。若要做“保护规则命中则完全不 inference”的成本对照，应使用**不同 entrypoint/recipe**，而不是同一 recipe 调 priority。

### 5. failure/timeout fallback 行为

- complexity 调用失败、超时、过载或返回无效答案时，signal 被标为 unknown/error；**不会仅因决策模型失败而自动拒绝请求**（`SR:src/semantic-router/pkg/classification/classifier_signal_systemone.go:399-404,611-659`）。
- 未显式设置 `rules.on_unknown` 时，失败条件实际按不匹配处理，请求可落到后续/default 决策；可显式设置：
  - `no_match`：不匹配；
  - `match`：按匹配处理（可用于保守升级到 Step 5）；
  - `fail_request`：返回 503 `decision_unresolved`。
  见 `src/semantic-router/pkg/decision/engine_unknown.go:27-48`、`src/semantic-router/pkg/extproc/routing_failure.go:41-44`。
- rule `timeout_ms` 默认 1000 ms；更外层 `signal_timeout_ms=0` 会从请求 deadline 推导（served request 默认 45s），但单次 complexity call 仍受 rule/deployment timeout 约束（`SR:src/semantic-router/pkg/config/systemone_signal.go:54-66,199-202,304-308`、`classifier_signal_systemone.go:849-876`）。
- **`deployments.<name>.fallbacks` 只为自定义 `signals.systemone` 启用，不为 application `complexity` 启用**（`classifier_signal_systemone.go:342-344`）。不要给 Kai 配 fallback 后假设 complexity 会切换。
- `on_signal_overload.action` 默认 `refuse`，不重试；设 `retry` 也只在 signal deadline 内重试过载调用（`SR:config/config.yaml:3242-3257`）。上游生成层 `global.router.fallback` 是路由成功后的 backend fallback，与决策模型失败无关。

### 6. 推荐集成路径与 config/preset 含义

推荐新增**实验专用** `step-router-semantic` entrypoint 和 `semantic-experiment` recipe，保留现有 `step-router`、static aliases 和生产模板不变：

- 使用 canonical v0.5 `recipes[].signals.complexity`，不要使用 v0.4 的 `hard/easy/threshold/composer/prototype_scoring`，也不要把 level 塞进 `name: difficulty:hard`；迁移规则见 `SR:src/semantic-router/pkg/config/config_forms_application.go:624-651`。
- 一个无 `labels` 的 complexity rule 通过条件标签匹配：`{type: complexity, name: difficulty, label: hard}`。若 rule 写 `labels: [hard]`，rule 自身可匹配 hard；无 labels 时 rule 自身不匹配，条件必须写 label（`SR:website/docs/tutorials/signal/application/complexity.md:65-73`）。
- complexity preset 没有 `Positive` 选项；固定提交的 `calibratedPredicateApplies` 不会给它安装默认 0.5 predicate（`SR:src/semantic-router/pkg/config/application_compile.go:254-267`）。**默认是模型 top-1 类**。需要概率门槛时在 condition 上显式写 `predicate: {gte: ...}`；每个类概率发布为 `complexity:<rule>:<label>`（`classifier_signal_systemone.go:892-965`）。
- 所有模型对 complexity 都是 zero-shot；Kai/Vela 2.0 均无 complexity 校准阈值。通用文档的 `uncalibrated_preset` 提示不能替代本任务自己的 calibration/validation。

### 7. 默认 primary 加载另一个大模型的风险

v0.5.0 会预声明 `primary=vela3-fast` 与 `vela-embedding`，但**只有被 consumer resolve 到的 deployment 才启动**（`SR:src/semantic-router/pkg/config/canonical_defaults.go:118-142`、`model_runtime_deployment.go:60-73,156-170`）。风险在于：

- 项目当前 `config/router.yaml` 没有 `global.model_catalog`；canonical defaults 会补出 `primary=vela3-fast`。
- 若新增 complexity 却不写 rule deployment 或 recipe/global binding，它会落到默认 decision model `primary`，意外加载 vela3-fast（约 6.1 GB 权重、12 GiB 下限），而不是 Kai。
- 上游 `config/fragments/signal/complexity/escalation.yaml` 就没有 deployment；直接复制会走默认 primary。

防止方式：显式 recipe `model_bindings.complexity: decision-kai`（或 rule `deployment`），不要改全局 `system.decision_model`；实验 recipe 只保留必要的 model-backed signals；校验 effective config/startup model inventory，确认实际 in-use 只有 `decision-kai`。若反过来把 `system.decision_model` 设为 Kai，必须确保没有未绑定的 `pii/hallucination` 等 span 规则，否则会在加载期因 `span_required` 失败，而不是自动再加载 vela3-fast。

## Kai artifact 核验

| 项目 | 固定 revision 的事实 |
| --- | --- |
| Repo / revision | `vllm-sr/Decision-2.0-Kai-0.6B@cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764` |
| Identity | `model_sha256=bb806f31a14d4532a1b5e00984442128f47f46cbbc68e57e7623327c81cfb983`；`manifest_sha256=ca7bf2cff1494a5bfc51f4271f52557da0f3ce3b6f0f6e7a2b4118cb4965e92e` |
| 架构 / 参数 | `Decision2Model`；Qwen3 decoder backbone，28 层、hidden 1024、16 Q heads / 8 KV heads；loaded 597,103,104（backbone 596,049,920 + head 1,053,184） |
| 实际文件 | repo 总量 1,522,607,361 bytes；`backbone/model.safetensors` 1,503,429,208 bytes；`decision_head.safetensors` 4,213,584 bytes；`tokenizer.json` 11,422,650 bytes |
| 上下文 | 包 `max_input_tokens=8192`；底座 config 的 `max_position_embeddings=32768` 不是该 decision 包的可用输入上限 |
| 任务 / 输出 | `choice`、`noul`、`score`；每个选项返回概率，不生成文本；`set` 由 Router 拆成每 label 一个 `noul`；不支持 `span` |
| 精度 / 量化 | CPU FP32；GPU BF16 autocast + FP32 head，BF16-exact Linear 驻留 BF16；HF tags 无 quantized，v0.5.0 文档明确“无量化包” |
| 硬件证据 | v0.5.0 记录 CPU、NVIDIA Hopper `cuda:sm_90`、ROCm；manifest 记录一个 ROCm GPU 与 CPU 测试 |
| 语言证据 | Kai 卡为英文，未给中文评测；底座 Qwen3-0.6B-Base 卡称预训练覆盖 119 种语言，但这是底座证据，不是 Kai 复杂度分类证据 |
| 自定义代码 | HF `AutoModel`/pipeline 需要 `trust_remote_code=True`，包内有 `configuration_decision2.py`、`modeling_decision2.py`、`pipeline_decision2.py` 与 `decision2/` runtime；v0.5.0 内置 `decision2` family 校验 manifest 后直接读权重，不执行包内 Python |
| v0.5.0 原生支持 | 是。内置表精确 pin 定 revision/identity；family 声明 `surfaces={"decisions"}`、`question_types=["choice","noul","score"]`；无需额外自定义 Python 服务，只有 Router 管理的 `vllm-srun` 进程 |

证据：

- HF 模型卡：<https://huggingface.co/vllm-sr/Decision-2.0-Kai-0.6B/blob/cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764/README.md>
- HF API（含每文件 byte size）：<https://huggingface.co/api/models/vllm-sr/Decision-2.0-Kai-0.6B/revision/cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764?blobs=true>
- 原始 manifest：<https://huggingface.co/vllm-sr/Decision-2.0-Kai-0.6B/raw/cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764/MODEL_MANIFEST.json>
- 原始 decision/backbone config：<https://huggingface.co/vllm-sr/Decision-2.0-Kai-0.6B/raw/cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764/decision_config.json>、<https://huggingface.co/vllm-sr/Decision-2.0-Kai-0.6B/raw/cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764/backbone/config.json>
- 上游 native registry/family：`SR:src/model-runtime/vllm_srun/registry/tables/decision2.py:7-17`、`families/decision2/family.py:51-63,187-230`、`families/decision2/package.py:1-7,99-155`
- 上游模型页：`SR:website/docs/model-runtime/supported-models/decision-2/kai-0-6b.md:14-67,97-132`
- 底座语言证据：<https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/README.md>

## 候选比较

比较口径：文件大小来自固定 revision 的 HF API/tree；“原生下载”指 v0.5.0 registry 实际拉取的文件，不等于 repo 页面总 storage。`C/N/S` = choice/noul/score。所有 native 候选都不需要额外自定义 Python 服务，但都需要 Router 内置 model runtime 进程。

| 候选（固定 pin） | 架构 / loaded 参数 | 文件大小 | 类型 / 自定义问题 / 概率 | 硬件与语言证据 | 自定义代码 / 量化 | v0.5.0 与 complexity 适配 |
| --- | --- | --- | --- | --- | --- | --- |
| **Decision-2.0-Kai-0.6B** `cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764` | Qwen3 / 0.597B | repo 1.523 GB；backbone 1.503 GB | C/N/S；任意运行时问题；每类概率；无 span | CPU、Hopper、ROCm；Kai 卡无中文专项 | HF 需 remote code；native 不导入；无量化包 | **native；可直接做 complexity baseline**；8K；中文待测 |
| **Vela-2.0-0.3B** `a3209a50dc3ebd7e3b7520440d8fba666000f4c4` | ModernBERT / 0.309B | repo 3.134 GB（含 ONNX 重复文件）；native 约 **1.27 GB** | C/N/S/set/span；任意问题；概率/span score | CPU、Hopper、NPU、ROCm；17 语言含 `zh/en`；8K | HF 需 remote code；native 不导入；FP32，x86 packed 非量化 | **native；更强的 Step Router 语言/硬件匹配**；complexity 仍 zero-shot |
| **vela3.1-pico-150m** `dad77ad7a83c884b3e608a58c13cf25beba00803` | UltraBERT / 0.153B | repo 0.823 GB；native 约 **0.616 GB**；int8 ONNX 0.209 GB 不被 native registry 拉取 | C/N/span；任意 C/N；概率；**无 S** | CPU 实测；15 语言含 `zh/en`；decision-only 32K，signal/span 8K | HF 有 custom code/server；native 不导入；int8 仅独立 ONNX 路径 | **native；最轻资源候选**；适合纯三分类 complexity，不适合后续 score 问题 |
| **vela3.1-pico-380m** `a79cbf66ee09245ef8f40f66afa9bcbd57ccf5a5` | UltraBERT / 0.381B | repo 2.131 GB；native 约 1.527 GB | C/N/span；概率；无 S | CPU；15 语言含 `zh/en` | HF custom code；native 不导入；无 native 量化 | native；general Decision Index 高于 pico-150m，但文件并不比 Kai 轻 |
| **vela3-fast** `7cbefd4b92b57234bd0ffb9872451e81abcdac79` | UltraBERT + adapters / 1.519B loaded | repo/native 约 **6.59 GB** | C/N/span；自定义 C/N；概率；无 S | CPU 验证；**English only**；32K | HF custom code；native 不导入；无量化包 | native；默认 primary；对 complexity 仍 zero-shot；不应误加载 |
| **vela3-lite** `c789afd6fbeaceb3c734b95b9ca3ad9772a7f434` | Qwen3.5 + LoRA / 0.903B | adapter repo 0.224 GB **+ 固定 d3-lite base** | C/N/S/span；自定义 C/N/S；概率 | GPU；上游文档称 multilingual；text/image/video | HF custom code；native 不导入；无量化包 | native；适合多模态/score，不是 text-only complexity 的轻量选择 |
| **Decision 2.0 更大尺寸**：Eos `3594047d69f476f1d01cf84c593e213fc3a4dfe0`；Sol `64235bef55dad29387dd16da7c90e038bf2f0972`；Nox `25e8f67d1b486c647222df3aac640d2d5d736bbe`；Lux `78bf3c03d9147aeb30b641edfe0e30ed04887ca5`；Vega `7aec49ae11a18741706da549ab626b9052795fe7` | 0.753B / 1.884B / 4.208B / 7.941B / 29.365B | repo 2.043 / 4.814 / 9.721 / 17.951 GB；Vega adapter 14.988 GB **+ Qwen3.8-27B base** | C/N/S；任意问题；概率；无 span | Eos CPU/GPU；Sol+ 主要 GPU；Vega 72 GiB；无 complexity 专项语言证据 | 同为 Decision2 remote-code 包；native 不导入；无量化包 | native；Eos 可作为稍大 challenger，Sol/Nox/Lux/Vega 当前无 complexity 证据支持其成本 |
| **Decision-1.0-Kai / Route** `79263ba4c4befac3845e7c1111c2c679d0716623` / `deed1f29dad146d2138588025afb83dbdaf3c133` | ModernBERT 三路径 / 0.572B | repo 3.392 / 6.017 GB | C/N/S；概率；无 span；**1K 输入** | CPU/GPU；Kai 卡明确英文+中文；Route 为 router signals 训练 | HF remote code；native 不导入；FP32 | native；Route 不训练 complexity；更旧、更大、上下文更短 |
| **Vela 1.0 Embedding / Qwen3-Embedding-0.6B** `1e57cebf5a7b7fec6e6973f05bbca97c5cca4436` / `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | ModernBERT 0.307B / Qwen3 0.596B | Vela native 约 2.49 GB（safetensors + ONNX weights）；Qwen3 权重 1.192 GB | **只有 embeddings**；无 class 问题/概率 | Vela 明确 `en/ar/es/ja/zh`；Qwen3 底座多语言 | Vela 无 remote code；Qwen3 sentence-transformers；无 complexity 量化 | native 但**不能做 complexity backend**；v0.4 示例库路径已移除 |
| **NVIDIA prompt-task-and-complexity-classifier** `fea1121511eafabaf7dd6fc66863dcb04f74defb` | DeBERTa-v3-base / 0.184B | 0.738 GB | 固定 11 task + 6 complexity dimensions；不是任意 label 分类；top1/top2 与数值分 | **English only**；512 tokens；A10G/CUDA 12、Volta+ 证据 | NeMo Curator 自定义模型代码；无 native family；无量化 | **非 native**；需自定义 System One 服务/适配；不适合直接替换 |
| **qwen3_generative_classifier_r16** `0f27c62886132c8e22ab88f5c699196083dfe716`；**mmbert-intent-classifier-merged** `bf8d3833707d1bb8f9237260c271ca0d5982462d` | Qwen3 0.6B + 0.040GB LoRA / ModernBERT 0.308B | 51.9 MB adapter + 1.19GB base / 1.230 GB | 固定 14 个 MMLU-Pro 学科；生成文本或 fixed-label classifier；无任意类概率契约 | qwen3 LoRA English；mmBERT 卡称 multilingual | PEFT/generative 或 Rust candle；mmBERT 可作 native `classify` head，但不是 decision surface | **非 complexity backend**；这是学科/意图分类，不是难度或 coding 复杂度 |
| **Vela-1.0-Encoder-307M-Shield** `a981a99eeb05a2859b88b5cee9af4352897ec4ec` | ModernBERT / 0.308B | top-level 1.230 GB；repo 3.773 GB | 固定安全轴；无 complexity；卡明确 “complexity … not covered” | 17 语言含 `zh/en`；CPU/GPU | 无 remote code；native `task_heads.classify` | native classifier，但**不能做 complexity** |

Decision 3.0 也均为 native C/N/S，但面向 text/image/video 且以 GPU 为主；固定 pins 为 `d3-edge@18d61df78684675463af9ae732872478845c5a79`、`d3-lite@a8d25a91ef75552803f7009d25b7bd435991abd9`、`d3-nano@3aeb1c22a5632aac72353c36b3d0111c40e7dbf4`、`d3-mini@a475367de0d8133a3c1a2a0dc12303d89cfa2ab4`、`d3-flash@521525effa79469d899a570726547dd7f00da3af`、`d3@cbff3a3cb0b074b6585fe9f747b9f9f5557a0e75`、`d3-turbo@689b3af198baaf6f11110be38a9daa7188dfd8ad`、`d3-ultra@52ba9e7a00402f9560c7fba8c039608e7ddee7fb`（`SR:src/model-runtime/vllm_srun/registry/tables/decision3.py:12-229`）。对当前 text-only complexity 没有已证明的轻量或质量优势，未列入首选。

### 比较判断

- **Kai 的价值**：v0.5.0 原生、精确 pin 定、8K、C/N/S 全覆盖、每类概率、CPU/GPU，适合作为本阶段可复现 baseline。
- **更轻候选确实存在**：pico-150m 原生文件约为 Kai 的 40%；Vela-2.0-0.3B 原生文件约为 Kai 的 84%，且保留 S/set/span 与明确 `zh/en`。
- **“更好”不能仅按参数或文件大小断言**：complexity 对所有族都是 zero-shot；Kai 的 JevArena、Vela 的 Decision Index、NVIDIA 的固定 taxonomy 不是同一复杂度任务基准。Vela-2.0-0.3B 是更合适的**中文/CPU 挑战者**，pico-150m 是**资源下限挑战者**，Kai 是**自定义 C/N/S baseline**。
- **不建议**为 Step Router 当前 text-only complexity 引入 NVIDIA/DeBERTa、生成式 MMLU LoRA 或 embedding；它们要么非 native，要么任务/输出契约不匹配。

**明确推荐**：Phase 4C-1 以 Kai 的固定 revision 作为可复现 baseline，同时把 Vela-2.0-0.3B 列为必需 challenger；若只允许部署一个模型、目标仅是本内置三分类 complexity 且面向中英文 CPU 流量，优先评估 Vela-2.0-0.3B（文档化语言、CPU/CUDA、类型和原生文件都更匹配），若只追求最小 footprint 则评估 pico-150m。完成同集评测前，不宣称任一模型在复杂度准确率上胜出。

## 实验用配置草案

以下仅展示新增块；应合并到项目现有 canonical v0.5 配置，不要替换现有 providers/entrypoints。关键是 **recipe binding 显式指向 Kai**，而不是依赖默认 `primary`。

```yaml
version: v0.5

global:
  model_catalog:
    deployments:
      decision-kai:
        provider: model_runtime
        artifact: vllm-sr/Decision-2.0-Kai-0.6B
        revision: cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764
        device: cpu                 # 或 cuda:0 / rocm:0；不要用 auto 做硬件归因
        routing_view:
          max_tokens: 8192          # 显式写清，便于审计；Kai 仍受 8192-token 包上限封顶
          head_share: 0.25
    # 不改 system.decision_model：保留默认 primary，但确保没有 consumer resolve 到它

entrypoints:
  - model_names: [step-router-semantic]
    recipe: semantic-experiment

recipes:
  - name: semantic-experiment
    model_bindings:
      complexity: decision-kai
    signals:
      complexity:
        - name: difficulty
          description: How difficult is this request to answer well?
          timeout_ms: 1000
    decisions:
      - name: step5-hard
        description: Hard requests keep the capability floor.
        priority: 400
        rules:
          operator: AND
          on_unknown: no_match
          conditions:
            - type: complexity
              name: difficulty
              label: hard
              # predicate: {gte: 0.60}   # 可选；阈值只能在 validation 上拟合
        modelRefs:
          - model: step5
        algorithm:
          type: static
          minimum_candidates: 1

      - name: flash-easy
        description: Only model-selected easy requests may use Flash.
        priority: 200
        rules:
          operator: AND
          on_unknown: no_match
          conditions:
            - type: complexity
              name: difficulty
              label: easy
        modelRefs:
          - model: step37-flash
        algorithm:
          type: static
          minimum_candidates: 1

      - name: step5-default
        description: Medium, unknown, and every unclassified request stay on Step 5.
        priority: 100
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: step5
        algorithm:
          type: static
          minimum_candidates: 1
```

若要测 hybrid，把现有 Keyword/Conversation/Context 规则复制到该实验 recipe 并保持更高 priority；但必须接受“所有请求仍调用 Kai”的成本语义。若要测“保护规则命中即零 inference”，另建不含 complexity 的 recipe/entrypoint。

### 建议的验收边界

1. 先做静态校验：effective config 中 `complexity` resolve 到 `decision-kai`，in-use deployments 不含 `primary`/`vela3-fast`；确认没有 `span_required`。
2. 同集比较 fixed Step 5、fixed Flash、当前 R2 规则、Kai model-only、hybrid-final；不能把保护规则收益归给 Kai。
3. 至少覆盖中英文、短/长输入、关键词在 head/tail/被截断区域、system/tool-only 异常信封、概率阈值边界、timeout/unavailable/overloaded。
4. 记录 top-1、完整类概率、原始/保留输入 hash、截断 bytes/tokens、decision latency、Router overhead、upstream latency、失败阶段与最终 selected model。
5. 在查看 final test 前冻结 model revision、prompt/preset、类别顺序、predicate、fallback/on_unknown、数据 split 与主指标；未做真实推理前不报告质量或资源收益。

## 证据索引

### 上游固定提交 `c7973f0a23e0bab9ba5ffef0c42abe9035ce89eb`

- 当前 complexity 语义与配置：`website/docs/tutorials/signal/application/complexity.md:5-11,65-87`
- System One deployment/binding/default/load checks：`website/docs/system-one/deploy/deployments.md:10-65,139-148,164-203`
- canonical preset 与 zero-shot 支持矩阵：`src/semantic-router/pkg/presets/catalog.go:121-128`、`website/docs/system-one/reference/support-matrix.md:20-30,45-60`
- application rule 编译与 deployment 优先级：`src/semantic-router/pkg/config/application_compile.go:12-35,179-235,254-295`
- 请求信号调度与 batching：`src/semantic-router/pkg/classification/classifier_signal_dispatch.go:68-170`、`classifier_signal_application.go:18-47`、`classifier_signal_systemone.go:326-367,399-404,611-737`
- 概率发布与条件匹配：`src/semantic-router/pkg/classification/classifier_signal_systemone.go:892-965`
- routing view/truncation：`src/semantic-router/pkg/classification/classifier_signal_routing_view.go:12-58,82-150`、`src/semantic-router/pkg/config/model_routing_view.go:8-42,82-98`
- 决策顺序与 unknown policy：`src/semantic-router/pkg/decision/engine.go:211-271,377-459`、`engine_unknown.go:27-48`、`selection.go:91-124`
- fallback 仅 custom systemone：`src/semantic-router/pkg/classification/classifier_signal_systemone.go:342-344`
- 默认 deployment 与 in-use 启动：`src/semantic-router/pkg/config/canonical_defaults.go:118-142`、`model_runtime_deployment.go:60-73,156-170`、`src/semantic-router/pkg/modelservice/manager.go:65-105`
- Kai native registry：`src/model-runtime/vllm_srun/registry/tables/decision2.py:7-17`、`families/decision2/family.py:51-63,187-230`
- v0.4 旧语义与迁移：`website/versioned_docs/version-v0.4/tutorials/signal/learned/complexity.md:5-11,52-90`、`src/semantic-router/pkg/config/config_forms_application.go:624-651`
- Decision 1/2/3 与 Vela pins：`src/model-runtime/vllm_srun/registry/tables/decision1.py:19-177`、`decision2.py:7-69`、`decision3.py:12-229`、`vela2.py:44-123`、`vela3.py:52-119`、`vela3_d3.py:40-133`、`vela3_pico.py:48-75`
- 项目当前规则基线：`config/router.yaml:52-200`、`docs/native-routing.md:23-40`

### Hugging Face 官方来源

- Kai：<https://huggingface.co/vllm-sr/Decision-2.0-Kai-0.6B/tree/cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764>
- Vela 2.0 0.3B：<https://huggingface.co/vllm-sr/Vela-2.0-0.3B/blob/a3209a50dc3ebd7e3b7520440d8fba666000f4c4/README.md>；<https://huggingface.co/api/models/vllm-sr/Vela-2.0-0.3B/revision/a3209a50dc3ebd7e3b7520440d8fba666000f4c4?blobs=true>
- pico-150m：<https://huggingface.co/vllm-sr/vela3.1-pico-150m/blob/dad77ad7a83c884b3e608a58c13cf25beba00803/README.md>；<https://huggingface.co/vllm-sr/vela3.1-pico-150m/tree/dad77ad7a83c884b3e608a58c13cf25beba00803>
- pico-380m：<https://huggingface.co/vllm-sr/vela3.1-pico-380m/tree/a79cbf66ee09245ef8f40f66afa9bcbd57ccf5a5>
- vela3-fast：<https://huggingface.co/vllm-sr/vela3-fast/blob/7cbefd4b92b57234bd0ffb9872451e81abcdac79/README.md>；<https://huggingface.co/api/models/vllm-sr/vela3-fast/revision/7cbefd4b92b57234bd0ffb9872451e81abcdac79?blobs=true>
- Decision 2.0 其他尺寸：<https://huggingface.co/api/models/vllm-sr/Decision-2.0-Eos-0.8B/revision/3594047d69f476f1d01cf84c593e213fc3a4dfe0?blobs=true>、<https://huggingface.co/api/models/vllm-sr/Decision-2.0-Sol-2B/revision/64235bef55dad29387dd16da7c90e038bf2f0972?blobs=true>、<https://huggingface.co/api/models/vllm-sr/Decision-2.0-Nox-4B/revision/25e8f67d1b486c647222df3aac640d2d5d736bbe?blobs=true>、<https://huggingface.co/api/models/vllm-sr/Decision-2.0-Lux-9B/revision/78bf3c03d9147aeb30b641edfe0e30ed04887ca5?blobs=true>、<https://huggingface.co/api/models/vllm-sr/Decision-2.0-Vega-27B/revision/7aec49ae11a18741706da549ab626b9052795fe7?blobs=true>
- Vela Embedding / Qwen3 Embedding：<https://huggingface.co/vllm-sr/Vela-1.0-Encoder-307M-Embedding/blob/1e57cebf5a7b7fec6e6973f05bbca97c5cca4436/README.md>；<https://huggingface.co/api/models/vllm-sr/Vela-1.0-Encoder-307M-Embedding/revision/1e57cebf5a7b7fec6e6973f05bbca97c5cca4436?blobs=true>；<https://huggingface.co/api/models/Qwen/Qwen3-Embedding-0.6B/revision/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3?blobs=true>
- NVIDIA complexity classifier：<https://huggingface.co/nvidia/prompt-task-and-complexity-classifier/blob/fea1121511eafabaf7dd6fc66863dcb04f74defb/README.md>；<https://huggingface.co/api/models/nvidia/prompt-task-and-complexity-classifier/revision/fea1121511eafabaf7dd6fc66863dcb04f74defb?blobs=true>
- 学科/意图 classifier：<https://huggingface.co/vllm-sr/qwen3_generative_classifier_r16/blob/0f27c62886132c8e22ab88f5c699196083dfe716/README.md>；<https://huggingface.co/vllm-sr/mmbert-intent-classifier-merged/blob/bf8d3833707d1bb8f9237260c271ca0d5982462d/README.md>
- Vela Shield（明确不覆盖 complexity）：<https://huggingface.co/vllm-sr/Vela-1.0-Encoder-307M-Shield/blob/a981a99eeb05a2859b88b5cee9af4352897ec4ec/README.md>
