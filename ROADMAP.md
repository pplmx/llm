# LLM 项目完整生命周期路线图

**最后更新**: 2026-07-30

这是一个动态更新的路线图, 用于追踪整个项目的进展. 项目采用迭代式开发, 每个阶段完成后都会有可用的功能增量.

## 项目现状总览

✅ **已完成的核心能力**:

- 现代化 Decoder-only Transformer 架构 (GQA, SwiGLU, MoE)
- 完善的分布式训练框架 (DDP, AMP, FSDP, Tensor 并行 + TP/DP 2D)
- 高质量工程实践 (5300+ 测试用例；CPU-clean 闸门 5100+ 全绿)
- 插件内核架构 (`runtime/` registries + setuptools entry points)
- 完整推理能力 (KV Cache, Top-k/Top-p 采样, 三种 GenerationBackend — eager/batched/speculative)
- 完整的模型评估框架 (Perplexity, Accuracy, F1, ROUGE, BLEU, chrF, lm-eval)
- 流式预训练骨架 + C4/The Pile/RedPajama 预设 + dedup 工具 + DVC 数据版本控制
- safetensors 权重加载/保存 + HuggingFace Hub 发布 (`compat/hf_loader` / `hf_publisher`)
- 8 种 PEFT 方法全支持 (LoRA/QLoRA/AdaLoRA/Prefix Tuning/IA³/BitFit/Adapter/Pfeiffer) + `PEFT_REGISTRY` + 服务化集成
- 完整模型导出 (ONNX + TorchScript + Export Registry)
- Checkpoint 格式统一 (ADR-006 + `llm migrate-ckpt` CLI)
- GPTQ 量化 + 混合精度量化 (CLI `llm quantize`)
- Paged Attention 全链路 + Prefix Caching + Continuous Batching
- 性能优化: `torch.compile`, KV Cache 优化, Gradient Checkpointing

> **架构边界** (详见 [docs/reference/architecture.md](docs/reference/architecture.md)):
>
> - `attn_impl=mla` 支持 KV cache (linear + paged)
> - 当前 MLA 是 placeholder 实现 (learnable latent queries + uniform-mean 输出); DeepSeek-V2-style latent-compressed K, V 是单独的 follow-up
> - Paged Attention serving 全链路已实现 ([ADR-004](docs/adr/004-paged-attention-serving.md))
> - 多模态 / 3D 并行尚无 registry 抽象, 需先补设计再开发

### 插件内核重构 (2026 Q2) ✅

四阶段收敛式 refactor, 统一扩展点而不大搬家:

- [x] **Phase 1**: `runtime/` + `ModelFactory`, 统一 `DecoderModel` 构造
- [x] **Phase 2**: `TokenizerFactory`, `TokenizedMapDataModule`, `SOURCE_REGISTRY`
- [x] **Phase 3**: `CheckpointContributor`, 动态 task CLI, PPO resume extra_state
- [x] **Phase 4**: `BACKEND_REGISTRY`, 合并 `PPOConfig`, 删除 `inference.py` shim, `pyproject.toml` entry points
- [x] **Wave 1–3**: 删 compat shim, 统一 Registry/KV/MoE, DataModule/Eval/Serving 收敛

---

## 下一步探索方向 🔭

> 优先级: **P1** 量化深化 / 多模态 spike → **P2** DeepSpeed / PP / 3D → **P3** 前沿技术探索

### 1. 预训练完善 ✅

- [x] 流式数据加载骨架 (`StreamingTextDataset`, `StreamingTextDataModule`, `HFStreamTextSource`)
- [x] 流式 checkpoint resume (`CheckpointContributor` + `stream_data_state`)
- [x] C4 / The Pile / RedPajama 预设配置 (CLI/YAML 模板, 复用 `SOURCE_REGISTRY`)
- [x] 数据质量过滤和去重工具 (`DedupTextSource` 包装层, 跨 run 持久化, T3 #39)
- [x] 主路径预训练教程与 e2e (Main Path #1 切片: `configs/streaming_local_demo.yaml` + `configs/streaming_c4.yaml` + 教程重写 + 6 e2e tests, 对齐 `llm train stream_lm`)
- [x] 数据版本控制 (DVC, P0 预训练 productization 最后一项: `src/llm/data/dvc.py` 懒加载 helper + `dvc.yaml` 模板 + `.dvcignore` + 23 unit tests, 配合 `source_fingerprint()` 计算 stable hash, 可选 `[dvc]` 依赖组, 无 dvc 时优雅降级)

### 2. 生态系统集成 ✅

- [x] HuggingFace 权重加载 (`from_pretrained`)
- [x] safetensors **加载** (`compat/hf_loader`)
- [x] ONNX 导出
- [x] OpenAI 兼容 Serving API (`/v1/chat/completions` + legacy `/v1/completions`；LangChain/LlamaIndex 可直接对接 HTTP)
- [x] safetensors **保存** (`compat/hf_publisher.save_pretrained`, shipped in #25)
- [x] checkpoint 格式统一 (P1, v2 split layout: `model.safetensors` + `meta.json` + `extra_state.pt`, 保留 backward-compat loader, ADR-006 + `llm migrate-ckpt` CLI 收尾)
- [x] TorchScript 导出 (可扩 `export/` 模块, Tier 3 #33)
- [x] Export registry (与 `BACKEND_REGISTRY` 对称, Tier 3 #32, 见 ADR-005)
- [x] 发布预训练模型到 HuggingFace Hub (`compat/hf_publisher.push_to_hub`, shipped in #25)

### 3. 多模态扩展 (P2, 阶段十二)

> 前置: `MultimodalDataModule` + `ModalityEncoderRegistry` 设计 spike ✅（已落地契约：
> `llm/multimodal/` registry + `LinearModalityEncoder` + 合成 `MultimodalDataModule` +
> `MultimodalModel`/`--task multimodal` 融合模型与训练流程，
> 纯 CPU，未硬改 `DecoderModel`；见 [ADR-013](docs/adr/013-multimodal-encoder-contract.md)）

- [x] 视觉编码器集成 slice 1 ✅（`VisionTransformerEncoder` 注册为 `"vit"`：消费原始
  图像 `[B,C,H,W]` → ViT 布局 image-token `[B,N(+1 CLS),embed_dim]`，patchify → 线性
  投影 + 位置编码 → N 个 pre-norm block（SDPA + MLP）→ 最终 LayerNorm；`with_cls` /
  `freeze_encoder` 可配；`MultimodalDataModule(modality="vit")` 合成图像 → 冻结塔
  特征 → prefix 融合 → decoder，CPU e2e 训练收敛；见 [multimodal guide](docs/guides/multimodal.md)）
- [x] 视觉塔在线训练 ✅（`MultimodalDataModule(..., train_encoder=True)` batch 携带原始
  图像 `[B,3,H,W]`,`MultimodalModel` forward 内 `encoder.encode(images)` 实时编码,
  视觉塔 → projector → 文本前缀**联合训练**,梯度可达视觉塔(CPU e2e 收敛 + 梯度断言);
  默认 `train_encoder=False` 保持冻结-预计算路径)
- [x] 图像-文本对齐模块 ✅（`ContrastiveAligner` + `contrastive_loss`,CLIP/SigLIP 风格
  对比对齐:共享投影 + L2 归一化 + 可学习温度,对称 InfoNCE / sigmoid 变体;消费视觉塔
  `[B,N,D]` 与文本 embedding,CPU 上检索准确率升至 ~1;见 [multimodal guide](docs/guides/multimodal.md)）
- [x] Visual Instruction Tuning ✅（`MultimodalDataModule(..., vit_instruction_len=N)`:
  `[instruction | response]` 样本,instruction 位置标签 `-100` → shift+CE 只监督
  response;图像前缀 + instruction 上下文条件化生成,CPU e2e loss 下降 + response
  准确率 >0.7;可叠加 `train_encoder=True` 变 LLaVA 式联合训练）→ **ROADMAP 12.1 全部完成**

### 4. 高效微调 ✅

- [x] QLoRA (NF4 量化 + LoRA)
- [x] AdaLoRA (SVD 形式 + 正交正则化 + 自适应剪枝, T3 #40 基础切片 + T3 #41 剪枝切片 + T3 #42 trainer 集成: EMA tracker + pruning callback + SFT/DPO 接入)
- [x] IA³ (T-Few 乘性 PEFT 基础切片: `IA3Linear` 包装器 + `apply_ia3` / `merge_ia3` / `unmerge_ia3` / `get_ia3_parameters` / `count_ia3_parameters` / `disable_ia3` / `enable_ia3` 模块级助手, 每层 `out_features` 训练参数, init 为 ones 保持恒等变换; trainer 集成切片 `TrainingConfig` 三个 opt-in 字段 `use_ia3` / `ia3_init_scale` / `ia3_target_modules` + `LanguageModelingTask.build_model` 自动 `apply_ia3` + SFT/DPO 继承 (DPO 包装 policy 与 reference 双模型))
- [x] BitFit (bias-only 微调: 基础切片 `apply_bitfit` 冻结所有参数 + 启用所有 `.bias` 后缀参数的梯度 + 保存原始 `requires_grad` 快照; `unapply_bitfit` / `get_bitfit_parameters` / `count_bitfit_parameters` / `is_bitfit_applied`
  模块级助手; trainer 集成切片 `TrainingConfig` 两个 opt-in 字段 `use_bitfit` / `bitfit_target_modules` + `LanguageModelingTask.build_model` 自动 `apply_bitfit` + SFT/DPO 继承 (DPO 包装 policy 与 reference 双模型); 无
  wrapper、无新参数、无 scheduler、无 merge — 最轻量级 PEFT 方法)
- [x] Adapter Layers (Houlsby 2019 bottleneck residual: 基础切片 `AdapterLinear` 包装器 (down Kaiming-init + activation + up zero-init) + `apply_adapter` / `merge_adapter` / `unmerge_adapter` /
  `get_adapter_parameters` / `count_adapter_parameters` / `disable_adapter` / `enable_adapter` 模块级助手; trainer 集成切片 `TrainingConfig` 三个 opt-in 字段 `use_adapter` / `adapter_bottleneck_dim` /
  `adapter_target_modules` + `LanguageModelingTask.build_model` 自动 `apply_adapter` + SFT/DPO 继承 (DPO 包装 policy 与 reference 双模型); Pfeiffer-only-after-FFN / Compacter / MAD-X 变体留待后续切片)
- [x] Prefix Tuning / P-Tuning (T2 PEFT 多 backend 切片完成: 基础切片 `PrefixCapableAttention` protocol + `MultiHeadAttention.forward(prefix_kv=...)` + `FlashAttention.forward(prefix_kv=...)` +
  `MultiLatentAttention.forward(prefix_kv=...)` + `PrefixTuningAttention` 包装器 + `apply_prefix_tuning` / `get_prefix_parameters` / `fold_reparameterization` 模块级助手; 训练切片 `TrainingConfig` 四个 opt-in 字段 +
  `LanguageModelingTask.build_model` 自动 `apply_prefix_tuning` + SFT/DPO 继承 (DPO 包装 policy 与 reference 双模型); `PrefixTuningAttention` 切换为 `PrefixCapableAttention` Protocol gate + 显式
  `num_kv_heads`/`head_dim` 属性检查 (防止 `@runtime_checkable` 让 `nn.Linear` 误判通过); Flash prefix 在 KV-cache 写之后、GQA repeat 之前拼接，prefix dtype 自动 cast 到 fp16/bf16 以满足 `flash_attn_func` 要求；MLA prefix 在 cache
  routing 之后、`_latent_attention` 之前拼接，同时 `attn_mask` 的 S_k 轴扩展 `prefix_len` 个 1（prefix 永远可见），linear `KVCache` 和 `PagedKVCache` 两条路径都支持; cross-backend save/load round-trip 一致 — wrapper 类是
  base-agnostic，`save_peft`/`load_peft` 对所有 8 个内置 PEFT 方法统一调度, prefix checkpoint 跨 backend 字节对齐)
- [x] **PEFT method registry** (T2 PEFT 切片完成: `PEFT_REGISTRY` + `apply_peft` / `merge_peft` / `unmerge_peft` / `disable_peft` / `enable_peft` / `get_peft_parameters` / `count_peft_parameters` 统一
  dispatch; 8 个内置方法 (`lora` / `qlora` / `adalora` / `prefix_tuning` / `ia3` / `bitfit` / `adapter` / `pfeiffer_adapter`) 注册为 `PEFTMethod` dataclass 记录; `llm.peft_methods` setuptools entry-point group
  开放第三方扩展; `TrainingConfig.peft_method` + `peft_kwargs` 加性字段 (legacy `use_*` 标志路径保留); SFT/DPO 继承; Pydantic validator 在 config-load 时拒绝未知方法)
- [x] **Pfeiffer Adapter (FFN-only variant)** (T2 PEFT #45 + #46 切片完成: 复用 `AdapterLinear` wrapper, 仅改 wrapping 目标为 MLP 层 (默认 `target_modules=["fc1", "fc2"]`); Pfeiffer 2020 论文, ~half Houlsby 参数; 8 个内置 PEFT 方法之一, 通过 `peft_method="pfeiffer_adapter"` + `peft_kwargs={"bottleneck_dim": N}` 启用; SFT/DPO 继承; 与 Houlsby 共存; Compacter / MAD-X 变体留待后续切片)
- [x] **PEFT adapter-only checkpoint save/load** (T2 PEFT #47 切片完成: `save_peft` / `load_peft` 跨 8 个内置方法统一调度, 只存 adapter 参数不存 base, format_version="1.0" 元数据信封; `PEFTMethod.is_applied` 字段决定 load 时是否自动 apply; override_kwargs 支持 adapter surgery (例如加载时扩 LoRA rank); QLoRA / BitFit / Prefix Tuning 三个特殊方法无差别支持 — registry-driven dispatch, 未来新增 PEFT 方法零成本接入)
- [x] **PEFT adapter-checkpoint trainer integration** (T2 PEFT #48 切片完成: `PEFTAdapterCheckpointCallback` 自动随 `build_callbacks()` 注册, `on_train_end` 调 `save_peft` 写 sidecar, 默认路径
  `{checkpoint_dir}/peft_adapter_{method}.bin` 避免方法切换时覆盖; `TrainingConfig.peft_save_path` 字段允许显式覆盖; 失败 swallow + log 不影响主 checkpoint; 与 AdaLoRA pruning callback 共存; 回归测试同步更新 — 旧 `build_callbacks() ==
  []` 预期改为 `not any(isinstance(c, AdaLoRAPruningCallback))`, 原意图 (registry path 不自动连 AdaLoRA pruning) 保留)
- [x] **PEFT serving integration** (T2 PEFT #49 切片完成: `ServingConfig` 新增四个 PEFT 字段 `peft_method` / `peft_kwargs` / `peft_adapter_path` / `peft_merge`, Pydantic validator 拒绝未知方法名 + 跨字段一致性 (无 method 不能设
  adapter_path/kwargs; bitfit/qlora/prefix_tuning 不允许 merge); 新 `src/llm/serving/peft_adapter.py` 暴露 `load_peft_into_model` / `merge_peft_into_model` 两个 helper (thin wrappers over registry);
  `load_model_and_tokenizer` 在 base ckpt 后应用 PEFT — 训练 → 推理闭环打通, 用户训完直接 `llm serve` + env var 即可用 adapter 服务化, 无需手动 wrap + load_peft; 28 unit tests + e2e tests 覆盖 LoRA / IA³ / BitFit / Adapter /
  Pfeiffer 全 8 方法 round-trip + merge + 跨字段校验 + base-only 回归保护 + "训练→保存→服务" 端到端)

### 5. 高级分布式训练 🔄

- [x] FSDP — `parallel_strategy=fsdp` + `wrap_model_for_training()` 已实现
- [x] Tensor Parallelism — `parallel_strategy=tp` (Megatron 风格 column/row 并行 + 全量 state-dict checkpoint)
- [x] TP + 数据并行 2D — `tp_size < world_size` `[DP][TP]` 网格, DP 组间梯度平均
- [x] MoE Expert Parallel — 复制门 + 按 expert 分片, 零命中反向死锁修复
- [x] Pipeline Parallelism v1 — `parallel_strategy=pp`, `ScheduleGPipe` 分阶段前向/反向, stage 划分于 transformer_blocks, 全量 global-name state-dict 收集/散播, PP 组全局梯度裁剪; 与串行 2-stage 逐位一致
- [x] Pipeline Parallelism v2 — PP+DP 2D (`pp_size` + DP 组梯度平均) / microbatch 重叠 (`pp_n_microbatches>1`) / AMP (bf16) 与 gradient checkpointing 支持均已落地; 剩余: stage 按需物化
- [x] 3D Parallelism (DP + PP + TP) — `parallel_strategy='3d'`: `PPTPRuntime` 列内 stage 间 P2P 前向/反向 + TP 列内张量并行, 跨列 DP 梯度平均; 4/8 进程 CPU/gloo 引擎 e2e (修 PP3D 接收张量非叶子 `.grad` 崩溃)
- [x] 真实 CUDA 分布式验证 — 8×A100-80GB 上 19 个 gpu-marked e2e 全绿: DDP 2/8-GPU, TP 2/4-GPU deep, TP+DP 2D 4/6-GPU, serving TP checkpoint, tensor-parallel 数值 parity; 修正 GPU 环境设备不一致 cluster
- [x] DeepSpeed ZeRO 集成（原生实现，非 DeepSpeed 封装）：Stage-1 `ZeroOptimizer` 优化器状态分片 + 按 rank 分片 checkpoint（`collective_state_dict()` 汇总，多 rank 断点续训已在 CPU/gloo 双 rank `engine.run()` e2e 验证）；Stage-2 `zero_stage: 2` 额外分片梯度（见 [ADR-014](docs/adr/014-zero-stage-2-activation-sharding.md)），真实 2 GPU NCCL 上已与全量优化器 bit-exact 对齐。两者均集成进引擎标准循环，见 [distributed guide](docs/guides/distributed.md)

---

## 阶段一: 基础建设 ✅

> **状态**: 已完成 | **完成时间**: 2024 年

- [x] **核心依赖与环境**: 使用 `uv` 管理 Python 依赖
- [x] **构建与打包**: 使用 `hatchling` (`pyproject.toml`)
- [x] **代码质量**: `ruff` (格式化), `ty` (类型检查), `.editorconfig`
- [x] **测试体系**: `pytest` (单元/集成测试), `pytest-cov` (覆盖率)
- [x] **自动化 (CI/CD)**: GitHub Actions (`.github/workflows`) 自动执行测试、构建和发布流程
- [x] **环境管理**: `Dockerfile` 和 `compose.yml` 已完成

---

## 阶段二: 数据工程 ✅

> **状态**: 已完成 | **最后更新**: 2026-07-30

- [x] **数据加载**: `src/llm/data/datasets/text.py` 用于读取和初步处理数据
- [x] **数据抽象**: `DataModule` (`data/base.py`) 封装数据集和数据加载器；`datasets/` 与 `modules/` 分层
- [x] **流式数据处理** (基础)
    - [x] `StreamingTextDataset` + `StreamingTextDataModule` + `StreamDataState` resume
    - [x] `SOURCE_REGISTRY` (`local` / `hf` / `dedup_local` / `dedup_hf` entry points)
    - [x] C4 / The Pile / RedPajama 预设配置
    - [x] 数据质量过滤和去重工具 (`DedupTextSource`, T3 #39)
    - [x] **数据版本控制**: `DVC` 懒加载 helper + `dvc.yaml` 模板 + `.dvcignore` (`src/llm/data/dvc.py`)

---

## 阶段三: 模型架构 ✅

> **状态**: 已完成 | **完成时间**: 2024-2025 年

- [x] **Transformer 基础**: `Embedding`, `PositionalEncoding`, `LayerNorm`, `RMSNorm`, `MLP` 等核心模块
- [x] **注意力机制**: `DotProductAttn`, `MHA` (多头), `MLA` (多查询)
- [x] **完整模型**: `DecoderModel` (`decoder.py`) 组装成一个完整的解码器架构
    - [x] `MoE` (专家混合) 模块已基础实现
    - [x] 实现并整合 `GQA` (分组查询注意力)
    - [x] 实现 `SwiGLU` 激活函数
    - [x] 优化 `MHA` 为统一 QKV 投影以提升计算效率

---

## 阶段四: 分词 ✅

> **状态**: 已完成 | **完成时间**: 2024 年

- [x] **原型分词器**: `SimpleCharacterTokenizer` 已实现, 用于快速验证
- [x] **生产级分词器**: 替换为基于 `tokenizers` 的 BPETokenizer
    - [x] 支持训练自定义 BPE 模型
    - [x] 集成到训练和推理流程中

---

## 阶段五: 模型训练 ✅

> **状态**: 已完成 | **完成时间**: 2024-2025 年

- [x] **训练框架**: `training/core/engine.py` 提供了灵活的训练和验证循环
- [x] **配置驱动**: `config.py` 支持通过配置来定义和调整实验
- [x] **任务抽象**: `BaseTask` 允许轻松定义新的训练目标
- [x] **大规模训练支持**:
    - [x] **分布式训练**: 实现并验证 `DDP` (数据并行) 基础流程
    - [x] **混合精度**: 实现自动 BF16/FP16 检测及 `torch.cuda.amp` 支持
    - [x] **检查点系统**: 实现 CheckpointManager 支持训练中断恢复
    - [x] **监控与日志**: TensorBoard 集成 (`TensorBoardCallback`)
- [x] **训练策略** ✅
    - [x] **预训练 (Pre-training)**: 流式骨架 + C4/The Pile/RedPajama 预设 + 主路径文档已完成
    - [x] **指令微调 (Instruction Fine-tuning)**: SFT task 已实现 (`training/tasks/sft_task.py`)

---

## 阶段六: 模型评估 ✅

> **状态**: 已完成 | **完成时间**: 2026 Q1

- [x] **评估指标**:
    - [x] **语言模型指标**: 实现 `Perplexity` (困惑度) 计算
    - [x] **下游任务指标**: 实现 `Accuracy`, `F1` 等分类指标
    - [x] **生成指标**: 实现 `ROUGE`, `BLEU`, `chrF` 等文本生成指标
- [x] **评估框架**: 建立标准化的评估流程, 支持训练时周期性评估和推理批量评估
    - [x] `BaseMetric` / `BaseTask` 抽象基类
    - [x] `LMTask` / `InferTask` 任务实现
    - [x] `EvaluationRunner` 统一评估运行器
    - [x] `EvaluationCallback` 训练集成
- [x] **lm-eval 集成**: 支持 MMLU, ARC, BoolQ, HumanEval 等标准基准

---

## 阶段七: 推理与部署 ✅

> **状态**: 基本完成 | **完成时间**: 2026 Q1

- [x] **推理 API**:
    - [x] **基础实现**: `generation/` 模块 (`eager.py` + `BACKEND_REGISTRY`)
    - [x] **核心功能**: 实现 `Greedy Search`, `KV Cache`, `Top-k/Top-p` 采样
    - [x] **采样健壮性**: `sample_next_token`/`sampling_probs` 拒绝非正 temperature（负值会静默反向采到最低分 token），temperature==0 仍走 greedy
    - [x] **采样参数校验**: `repetition_penalty<=0`（0→inf、负→翻转）与 `top_k<1`（torch.topk 晦涩崩溃）改为清晰 `ValueError`
- [x] **模型服务化**:
    - [x] 使用 `FastAPI` 将推理功能封装成一个 REST API 服务
    - [x] 支持流式输出 (Server-Sent Events)
    - [x] Prometheus 监控集成
    - [x] API Key 认证
    - [x] 实现批处理推理支持 (`/batch_generate` 端点)
    - [x] 添加请求队列和并发控制 (`asyncio.Semaphore` + timeout)
    - [x] 实现优先级调度 (`PriorityScheduler`)
- [x] **推理主路径对齐** (Main Path #3 切片完成: `configs/serve_local_demo.yaml` 冒烟 (回环 host + dummy 模型 + 无 auth, CPU 几秒可起) + `configs/serve_pretrained.yaml` 生产预设 (256×6 checkpoint + HF tokenizer + LoRA adapter
  sidecar + paged attention + prefix cache + torch.compile + batched backend + api_key 公开主机守卫); `ServingConfig.from_yaml()` 类方法 (与 `Config.from_yaml()` 对称 —— env vars 与 YAML 两种风格等价); 教程
  `docs/tutorials/03-inference.md` 重写对齐 `llm serve` 主路径 — 30 秒上手 (无 checkpoint 冒烟) + YAML/env vars 配置风格 + OpenAI 兼容 `/v1/chat/completions` + `/generate` 流式 + `/metrics` 域内指标 (tokens / batch fill / KV
  cache hit / inflight) + 训练→服务 PEFT 闭环 (T2 PEFT #47-#49 一条龙) + 认证安全 (HMAC-SHA256 timing-safe + 公开主机守卫 T2 #7) + 结构化 JSON 日志 + Prometheus PromQL 查询样例 + 故障排除 (CUDA OOM / PEFT 加载失败 / 公开主机无 key / 请求超时 /
  batch fill 不变化) + 生产化 (性能开关按场景 / Docker / 客户端集成); 14 个新 e2e tests 在 `tests/e2e/test_serve_main_path.py` 覆盖 YAML 良构 + 端到端启动 + OpenAI chat completions round-trip + generate round-trip + generate 流式 +
  /metrics 域内指标 + invalid request 结构化错误 + 公开主机守卫拒绝无 key 启动 + 回环 host 无 key 成功启动 + X-API-Key / Bearer / 无 key / 错 key 四种认证路径 + LoRA train→save→serve→forward-不同于-base 端到端 (PEFT 闭环 headline 测试))
- [x] **性能优化** (基础) ✅ *阶段十*
    - [x] 集成 `torch.compile` 到推理流程 (可选配置)
    - [x] Paged Attention — full forward path ([ADR-004](docs/adr/004-paged-attention-serving.md))
    - [x] 实现推理缓存机制 (Prefix Caching)

---

## 阶段八: 测试与质量保证 ✅

> **状态**: 持续进行 | **最后更新**: 2026-07-30

- [x] **单元测试**: 核心模块覆盖, 目前 5300+ 个测试用例（`uv run pytest --co` 为准；CPU-clean 闸门跑 5100+）
- [x] **测试架构**: `tests/support/` 共享层 + 分层 conftest (见 `AGENTS.md`)
- [x] **代码质量**: 全面应用 `ruff` 规范并修复所有 lint 问题
- [x] **集成测试**:
    - [x] 完善 `MoE` 动态专家路由的深度集成测试
- [x] **端到端 (E2E) 测试**: 完整的 "训练-评估-推理" 全流程 (`utils/e2e.py`)

---

## 阶段九: 文档与社区 🔄

> **状态**: 持续完善 | **最后更新**: 2026-07-30

- [x] **基础文档**: `README`, `CONTRIBUTING` 等已存在
- [x] **训练框架文档**: 8 个详细的训练框架文档 (components, flow, guides 等)
- [x] **开发者文档**:
    - [ ] 完善代码内文档 (docstrings)
    - [x] 使用 `MkDocs` 生成文档网站 (Material 主题 + GitHub Pages)
- [x] **用户文档**: 3 个主路径教程 (`docs/tutorials/01-pretraining.md` / `02-finetuning.md` / `03-inference.md`) + 32 个主题指南 (`docs/guides/`), 全部接入 MkDocs 导航
- [x] **示例**: 提供 `Jupyter Notebook` 示例, 展示框架的核心功能 (`notebooks/quick_start.ipynb`)

---

## 阶段十: 性能优化与加速 🚀

> **优先级**: P1 (高) | **状态**: 基本完成 | **预计时间**: 2025 Q2-Q3 | **预计工作量**: 2-3 个月

### 目标

优化推理和训练性能, 降低延迟和显存占用, 提升吞吐量.

### 关键指标

- 推理延迟降低 50%+
- 显存占用降低 30%+
- 训练吞吐提升 40%+

### 任务清单

#### 10.1 Flash Attention 集成

> [!NOTE]
> `attn_impl="flash_attn"` 已实现并注册（`src/llm/core/attn/flash_attn.py`，
> 经 `ATTENTION_REGISTRY` 接入），支持 GQA/MQA、KV cache、prefix tuning 与
> TP 分片；`flash-attn` 是可选依赖（`llm[perf]`，只有 sdist，需在 CUDA 主机上
> 现场编译）。未装该包时注册表项仍在，实例化时给出清晰错误。
> 性能基准测试尚未做——见下面第三项。

- [x] 集成 Flash Attention 2 (`FlashAttention` wrapper + `llm[perf]` 可选依赖 + `ATTENTION_REGISTRY` 注册)
- [x] 在 MHA 和 GQA 中启用 Flash Attention (GQA/MQA 经 `num_kv_heads` 支持；与 MHA 同一套
      projection/KV-cache 接口，`tests/training/distributed/test_tensor_parallel.py` 覆盖 TP 下的

  ```text
  flash 前向/梯度 parity)
  ```

- [x] 推理基准对比工具 (`scripts/benchmark_inference.py`：`--attn-impl` **可重复传入**，一次运行
      即在同一 prompt / token 预算下测量多个实现并打印对比表：逐实现延迟、tok/s、相对瓶颈项的

  ```text
  speedup 与延迟比，不可用的后端记为 SKIPPED 而不中断整轮对比。延迟分位数使用 nearest-rank，
  保证报告值是实际观测到的延迟（`statistics.quantiles` 会插值出超出样本范围的数字，实测
  `[1.0…1.8, 10.0]` 给出 p95=13.69/p99=17.30，最大值只有 10.0）。
  **三路对比已跑通**：`flash_attn` 此前因 PyPI 只发 sdist、本机编译失败而缺席，改用 Astral GPU
  索引（`pyproject.toml` 的 `[[tool.uv.index]]`，见 [inference guide](docs/guides/inference.md)）
  装到预构建 wheel 后 `FLASH_ATTN_AVAILABLE is True`。A100 实测（小模型，50 tokens，3 轮平均）：
  ```

  ```text
  | impl | avg latency | avg tok/s | speedup |
  | --- | --- | --- | --- |
  | `mha` | 0.0481s | 499.10 | 1.00x |
  | `mla` | 0.0740s | 417.75 | 0.84x |
  | `flash_attn` | **0.0292s** | 485.41 | 0.97x |
  ```

  ```text
  `flash_attn` 延迟最低（0.61x 于 baseline）但 tok/s 略低，说明这个规模下瓶颈不在注意力算子本身；
  要得出长上下文下的结论需要更大的模型与更长的序列。仍待补的是**跨规模/跨上下文的吞吐曲线**，
  以及把这些数字固定成回归门槛（避免性能悄悄退化）。
  ```

- [ ] 建立性能回归门槛（需要一个稳定、独占的 GPU 环境；当前机器常有其他任务占用显存，
      同一测试的耗时波动可达数倍，不足以作为门禁）

#### 10.2 高级推理优化

- [x] 优化 KV Cache 内存布局和管理 (`KVCache`, per-slot buffers)
- [x] 实现 Continuous Batching (`ContinuousBatchingEngine`)
- [x] 实现请求级别动态调度 (`PriorityScheduler`)
- [x] Prefix Caching (`SlotPrefixCache`)
- [x] Paged Attention — full forward path through `MultiHeadAttention` /
      `ContinuousBatchingEngine` ([ADR-004](docs/adr/004-paged-attention-serving.md))

#### 10.3 编译优化

- [x] 深度集成 `torch.compile` (推理和训练)
- [ ] 自定义 CUDA kernels (关键路径)
- [ ] 优化算子融合策略

#### 10.4 内存优化

- [x] 实现 Gradient Checkpointing
- [x] 优化激活值重计算策略 (通过 Gradient Checkpointing)
- [ ] 减少峰值显存占用

---

## 阶段十一: 模型对齐与 RLHF 🚀

> **优先级**: P1 (基本完成) | **状态**: 基本完成 | **预计时间**: 2025 Q3-Q4 | **预计工作量**: 3-4 个月

### 目标

实现完整的模型对齐流程, 支持 RLHF、DPO 等对齐技术.

### 关键指标

- 完成 SFT → RLHF → DPO 完整流程
- 模型对齐质量达到可用标准
- 支持自定义偏好数据集

### 任务清单

#### 11.1 监督微调 (SFT)

- [x] 实现完整的 SFT 数据处理流程
- [x] 支持多种指令格式 (Alpaca, ShareGPT, etc.)
- [x] 实现高效的 padding 和 masking 策略
- [x] **SFT 主路径对齐** (Main Path #2 切片完成: `configs/sft_local_demo.yaml` 离线 Alpaca JSONL 冒烟 (CPU 几秒) + `configs/sft_alpaca.yaml` 生产 Alpaca (256×6, GPT-2 BPE, AMP, lr=2e-5); 教程
  `docs/tutorials/02-finetuning.md` 重写对齐 `llm train sft` 主路径 — Alpaca JSONL 三段式 (instruction/input/output) + Alpaca template + prompt-mask-only-on-response 损失 + PEFT (`peft_method` + `peft_save_path`)
  通过 T2 PEFT #47-#49 服务化一条龙; 6 个新 e2e tests 在 `tests/e2e/test_sft_main_path.py` 覆盖 YAML 良构 + 端到端运行 + 损失有限 + checkpoint 保存 + PEFT adapter sidecar 保存)

#### 11.2 RLHF (Reinforcement Learning from Human Feedback)

- [x] 实现 Reward Model 训练
- [x] 实现 PPO (Proximal Policy Optimization) 训练器
- [x] 添加 KL 散度约束和 Value Head
- [x] 实现经验回放和优势估计 (GAE)

#### 11.3 DPO (Direct Preference Optimization)

- [x] 实现 DPO 损失函数
- [x] 支持偏好数据集处理
- [x] **对比 DPO vs RLHF 性能** (`aligner_benchmark.py` 在同一个合成偏好任务上分别跑 `DPOTask` 与 `PPOTask`：DPO 的 `preference_fraction` 0 -> ~1 稳定收敛，PPO 只报告有限 mean-reward 轨迹、小 CPU 预算下波动难收敛——真实对比结论见 [docs/guides/dpo_vs_ppo.md](docs/guides/dpo_vs_ppo.md))
- [x] **DPO 主路径对齐** (Main Path #2 切片完成: `configs/dpo_local_demo.yaml` 离线 chosen/rejected JSONL 冒烟 + `configs/dpo_ultrafeedback.yaml` 生产 UltraFeedback (256×6, lr=5e-7 比 SFT 小一个量级,
  gradient_checkpointing=true); `TrainingConfig.dpo_beta` 字段 (默认 0.1, gt=0 validator); `TrainingConfig.max_steps` 字段 (默认 0, ge=0 validator); 教程 §3 覆盖 DPO 与 SFT 的关键差异 (2× memory / beta / lr 尺度 / SFT→DPO
  两阶段) + DPO loss 公式; 4 个新 e2e tests 在 `tests/e2e/test_dpo_main_path.py` 覆盖 YAML 良构 + 端到端运行 + 损失有限 + policy/reference 初始权重一致 (DPO log-ratio loss 的结构性前提))

#### 11.4 其他对齐技术

- [x] 研究并实现 RLAIF (AI Feedback: `TargetTokenJudge`/`prefer_batch` + `AIFeedbackDataModule`，judge 标定 chosen/rejected 对，复用 `--task dpo`；CPU e2e 显示 DPO 策略逐渐偏好 judge 选中的响应；见 [docs/guides/rlaif.md](docs/guides/rlaif.md))
- [x] 实现 GRPO (Group Relative Policy Optimization: `group_advantages` z-score + 裁剪 `GRPOLoss` + `--task grpo`，合成奖励分组 CPU e2e 显示组奖励随训练提升；见 [docs/guides/grpo.md](docs/guides/grpo.md))
- [x] **探索 Constitutional AI** (规则式 constitution judge + 自批判→改写循环的 CPU 切片：`ForbiddenToken`/`EndsWithToken` 原则 + `critique`/`revise`，e2e 显示改写版全合规且分数严格上升；见 [docs/guides/constitutional.md](docs/guides/constitutional.md))
- [x] 实现 Rejection Sampling (`rejection_sample` top-K/threshold 选择 + `RejectionSampleDataModule` SFT-on-selected，CPU e2e 显示保留集平均奖励高于原始样本且 SFT 后保留响应似然提升；见 [docs/guides/rejection_sampling.md](docs/guides/rejection_sampling.md))
- [x] **实现 SimPO** (reference-free、长度归一化偏好优化: `--task simpo`，`simpo_beta`/`simpo_gamma`/`simpo_lambda`，复用 `DPODataModule`；CPU 单元/方向性/引擎 e2e 验证选择更受偏好项；见)

---

## 阶段十二: 多模态扩展 ⏭️

> **优先级**: P2 (中) | **预计时间**: 2026 H2 | **预计工作量**: 3-4 个月
>
> **前置条件**: 设计 `MultimodalDataModule` + 模态 encoder registry, 再集成 CLIP/SigLIP

### 目标

扩展模型能力至多模态, 支持图像-文本、音频-文本等多模态任务.

### 关键指标

- 支持至少 2 种模态 (视觉 + 文本)
- 多模态预训练/微调流程完整
- 性能达到 baseline 水平

### 任务清单

#### 12.1 视觉-语言模型

- [x] 集成视觉编码器（CLIP/SigLIP 风格 `VisionTransformerEncoder`,注册 `"vit"`,
;含可训练塔 `train_encoder` 与对比对齐 `ContrastiveAligner`,
,见 [multimodal guide](docs/guides/multimodal.md)）
- [x] 实现图像-文本对齐模块（`ContrastiveAligner` + `contrastive_loss`,InfoNCE/SigLIP,
）
- [x] Visual Instruction Tuning（`vit_instruction_len` 掩码 `[instruction|response]`
  SFT ）→ **12.1 完成**
- [ ] 多模态预训练（真实数据集接入 + 大规模训练管线）

#### 12.2 音频扩展

- [x] 集成音频编码器（Whisper-style `AudioSpectrogramEncoder`,注册 `"audio"`,
;原始频谱管线 + 可训练塔与 vision 共用 `modal_samples` 键）
- [x] 实现语音识别和生成（转写↔频谱 codec `multimodal/asr.py` + `MultimodalModel.generate()`
  音频条件贪心解码 + held-out 转写 e2e ~1.0;见 [multimodal guide](docs/guides/multimodal.md)）
- [x] 支持语音指令微调（`audio_asr=True` 复用 `vit_instruction_len` 掩码
  `[instruction | transcript]` SFT,音频决定转写内容 ）→ **12.2 完成**

#### 12.3 统一多模态接口

- [x] 设计通用的多模态数据接口（`MultimodalDataModule` 定义 batch 契约
  `{"input_ids","labels","modal_embeds"}`，`MODALITY_ENCODER_REGISTRY` 统一
  模态编码器注册；不硬改 `DecoderModel`——见 [ADR-013](docs/adr/013-multimodal-encoder-contract.md)）
- [x] **实现模态特定的预处理器**（图像→token 预处理器研究切片 `multimodal/preprocess.py`: `patchify` 把 `[B,C,H,W]` 切成 `[B,N,C*p*p]` patch + `ImagePatchPreprocessor`（learned linear 投影 + ViT 式可学习 positional embedding）；CPU parity——patchify===手工切片参考、输出 `[B,N,embed]` 且确定、投影/pos_embed 可微；见 [docs/guides/multimodal_preprocess.md](docs/guides/multimodal_preprocess.md)）
- [x] 构建多模态 tokenizer（`multimodal/tokenizer.py`: `DiscreteImageTokenizer` 把连续的
  `[B,N,embed_dim]` 图像 token 量化为有限词表的离散 id——VQ-style 码本 + 精确最近邻
  （float64 搜索，避免 float16 在 768 维时平方上溢导致 argmin 恒为 0）+ k-means++ 初始化
  （避免死码）+ 坍缩指标（`usage_fraction` / `perplexity`）+ straight-through 估计器 +
  `vocabulary_offset` 与文本共用 id 空间；22 个测试对照暴力参考与理论边界；见
  [multimodal tokenizer guide](docs/guides/multimodal_tokenizer.md)）

---

## 阶段十三: 量化与压缩 🚀

> **优先级**: P2 (基本完成) | **状态**: 基本完成 | **预计时间**: 2025 Q4-2026 Q2 | **预计工作量**: 3-5 个月

### 目标

实现模型量化和压缩, 降低模型大小和推理成本, 支持边缘设备部署.

### 关键指标

- 模型大小减少 50%+
- 推理速度提升 40%+
- 精度损失 < 2%

### 任务清单

#### 13.1 Post-Training Quantization (PTQ)

- [x] 实现 INT8 PTQ
- [x] 实现 INT4 PTQ
- [x] 支持混合精度量化 (mixed-precision GPTQ via `LayerQuantPolicy`: `src/llm/quantization/_policy.py` 算法无关原子 policy + `GPTQConfig.layer_policies` 字段 + `quantize_model_gptq` per-layer dispatch; per-layer 4/8-bit 共存，user-driven 配置; ADR-008; 37 新 tests; 零回归对 simple-PTQ / 既有 GPTQ)

#### 13.2 Quantization-Aware Training (QAT)

- [x] **实现 QAT 训练流程**（`TrainingConfig.use_qat`/`qat_bits`/`qat_quant_activation`/`qat_target_modules` + `LanguageModelingTask.build_model` 在 `use_qat=True` 时 `apply_fake_quant` 包裹匹配的 `nn.Linear`；engine 冒烟 `test_qat_engine_trains_with_finite_loss` 有限损失）
- [x] **支持 fake quantization**（动态 scale 对称 fake quantizer `FakeQuantize` + `FakeQuantLinear` + STE `ste_round`，4/8-bit、per-channel/per-tensor；见 `src/llm/quantization/fake_quant.py`）
- [x] **优化量化参数搜索**（重建误差驱动的参数搜索研究切片 `quantization/param_search.py`: 对 `(bits, granularity)` 用真实 `FakeQuantize` 计算归一化 MSE 并取最小；CPU parity——bit 越多误差不增、per-channel≤per-tensor、best===argmin；见 [docs/guides/quant_param_search.md](docs/guides/quant_param_search.md)）

#### 13.3 高级量化技术

- [x] **集成 GPTQ** (Frantar 2022): `src/llm/quantization/gptq.py` (算法 + 双入口) + `_gptq_layer.py` (真打包 4-bit，2 weights/byte int8) + 公共 API 导出；支持 `bits ∈ {4,8}` / `group_size ∈ {-1,128,...}` / `sym` / `percdamp` / `blocksize` / `act_order` / `target_modules`；54 unit + e2e tests；零回归对现有 simple-PTQ；ADR-007；AWQ / SmoothQuant / GGUF 留待后续切片
- [x] **集成 AWQ** (Lin et al., MLSys 2024): `src/llm/quantization/awq.py` (算法 + 双入口) + `_awq_layer.py` (打包存储 + per-input-channel `input_scales` 运行时补偿)；组因子化 2 的幂网格搜索，salient 通道 (激活均值大) 权重放大、输入 `x/s`
  补偿，重建误差显著低于 naive RTN (约 2.5x)；可选 `clip_ratio` 抑制 outlier；`LayerQuantPolicy` 复用支持 per-layer 混合精度；42 新 tests 全绿；零回归对 GPTQ / simple-PTQ；ADR-009；跨层 folding 与 SmoothQuant / GGUF 留待后续切片
- [x] **集成 SmoothQuant** (Xiao et al., ICML 2023): `src/llm/quantization/smooth.py` (算法 + 双入口) + `_smooth_layer.py` (int8 权重 per-row scale + 每张量激活 fake-quant + `input_scales` 平滑补偿)；平滑因子 `s = act_max^α
      / w_max^(1−α)`，默认 α=0.5，可选 per-layer α 网格搜索；非搜索路径只累积 per-channel max-abs 激活 (O(in_f) 内存，per-tensor 激活 scale 有闭式解)；`LayerQuantPolicy` 复用 + `__post_init__` fail-fast；39 新 tests 全绿 (outlier

  ```text
  激活下重建误差比无平滑低约一个数量级)；零回归对 GPTQ / AWQ / simple-PTQ；ADR-010；跨层 folding / INT8 GEMM kernel / 非对称留待后续切片
  ```

- [x] **GGUF 格式支持** (ADR-011): `src/llm/export/gguf/` 分层实现 GGUF v3 容器
      (`spec.py` 格式常量/枚举/header/tensor-info + `metadata.py` 类型化 KV +

  ```text
  `reader.py` / `writer.py`，32 字节对齐、dims 逆序、原子写入) 与 Q4_0/Q8_0
  块量化 (`quant.py`，镜像 ggml 参考数学，字节级兼容 llama.cpp)；以
  `llm.export_backends` entry point 接入 `EXPORT_REGISTRY`，`export_model("gguf", ...)`
  可用；默认 F16，`quantize="q4_0"/"q8_0"` 量化 ndim≥2 且末维为 32 倍数的权重；
  116 新 tests 全绿 (format/quant/round-trip/corrupt/registry)；零回归对
  ONNX / TorchScript；K-quants / mmap / llama.cpp 架构 key 留待后续切片
  ```

#### 13.4 模型压缩

- [x] 实现知识蒸馏 (Hinton temperature-scaled KL: `DistillationLoss` + `--task distill`，teacher 从 CheckpointManager checkpoint 加载并冻结；见 [docs/guides/distillation.md](docs/guides/distillation.md))
- [x] 实现模型剪枝 (`PrunedLinear` weight_mask + `llm prune` CLI，magnitude/random 策略 + ratio/method 配置旋钮；见 [docs/guides/pruning.md](docs/guides/pruning.md))
- [x] 探索低秩分解 (`LowRankLinear` SVD U-V 因子化 + `llm decompose` CLI，rank / rank-ratio 旋钮 + 压缩比 / 重建误差报告；见 [docs/guides/lowrank.md](docs/guides/lowrank.md))

---

## 阶段十四: 生态系统集成 ✅

> **优先级**: P1 (已完成) | **状态**: 基本完成 | **预计时间**: 2025 Q3-2026 Q2 | **预计工作量**: 4-6 个月

### 目标

与主流 LLM 生态系统集成, 提高项目可用性和互操作性.

### 关键指标

- 兼容 HuggingFace API
- 支持主流模型格式导出
- 可被 LangChain/LlamaIndex 直接使用

### 任务清单

#### 14.1 HuggingFace 集成

- [x] 实现 `from_pretrained` 加载功能
- [x] 支持 HuggingFace 权重转换
- [x] 实现模型架构检测和映射
- [x] safetensors **加载** (`compat/hf_loader`)
- [x] safetensors **保存** (`compat/hf_publisher.save_pretrained`)
- [x] 发布模型到 HuggingFace Hub (`compat/hf_publisher.push_to_hub`)

#### 14.2 模型导出

- [x] 实现 ONNX 导出 (`export/onnx.py`)
- [x] Export registry (统一 ONNX / TorchScript / 未来格式, `export/registry.py`)
- [x] 实现 TorchScript 导出 (`export/torchscript.py`)
- [x] 实现 GGUF 导出 (`export/gguf/`: GGUF v3 容器 + F16/F32/Q4_0/Q8_0,
      `llm.export_backends` entry point, ADR-011)
- [ ] 支持 TensorRT 优化 — **前置条件已完成**，剩下的是 engine 构建与动态 shape
      profile 管理。

  ```text
  - 导出路径现已支持 KV cache：`export_decoder_for_generation`（prefill + decode
  两张图，增量解码与 eager 误差 < 5e-7，registry 名 `onnx-generation`），
  见 `src/llm/export/onnx.py`。
  - 可行性详情见 [ADR-016](docs/adr/016-tensorrt-coreml-feasibility.md)：ONNX 产物
  23 个算子全部 TensorRT 原生支持、opset 17、动态轴有效、数值误差 float32 量级。
  - 该冗余问题原文记录为：导出强制 `use_cache=False` 时每个 token 要重算整个
  前缀，实测 10.3× —— 现已修复。
  - **阻塞**：TensorRT 没有 Python 3.14 的预编译 wheel
  （`no wheels with a matching Python ABI tag (e.g., cp314)`），本机装不上，
  需 Python ≤3.13 环境或 NVIDIA NGC 容器才能继续。
  ```

- [ ] 探索 Core ML 支持 (iOS 部署) — 同见 [ADR-016](docs/adr/016-tensorrt-coreml-feasibility.md)：Core ML 仅支持 CPU / Apple Silicon，本机是 A100，**无法在本机验证任何产物**，只能做静态检查；需 Apple 硬件才能推进。

#### 14.3 应用框架集成

- [x] LangChain / LlamaIndex 官方 adapter 示例 — **无需写 adapter**：两者都直接对接 OpenAI 兼容层，示例见 `examples/langchain_demo.py` / `examples/llamaindex_demo.py`（均以真实服务实测跑通）。过程中发现并修复了一个真实兼容缺陷：OpenAI 已弃用 `max_tokens`、改用 `max_completion_tokens`，而 `ChatOpenAI` 只发新名字，服务端原先只认旧名字，导致 `max_tokens=8` 的请求静默跑默认 50
- [x] 提供标准化 HTTP API (OpenAI 兼容层)

#### 14.4 模型共享

- [ ] 建立模型仓库
- [ ] 发布预训练模型权重
- [x] 提供模型卡片和文档（`compat/model_card.py`: `ModelCardData` + `build_model_card`，
  `save_pretrained` 默认写出 Hub 可渲染的 `README.md`（front matter 的 license / language /
  tags / datasets / base_model + 模型细节表 + 训练摘要 + 用法 + 限制说明），`push_to_hub`
  原样上传并以 repo 名作标题；架构事实取自刚写盘的 `config.json`，`huggingface_hub.ModelCard`
  可解析；见 [inference guide](docs/guides/inference.md#model-card)）
- [x] 实现模型版本管理（三块拼成：① 每个 checkpoint 的 `meta.json` 记录产出它的 `llm_version`，
  resume 时经 `CheckpointManager.loaded_llm_version` 与日志暴露，旧 checkpoint 报 `unstamped`
  而非猜版本；② `llm inspect-ckpt` 只读 `meta.json` 不加载权重，`--all` 列出目录内全部快照并按
  数字 epoch 排序、`--json` 供脚本消费、`--diff` 用与 resume 相同的比较做兼容性预检（不一致退出码
  2）；③ 检查点 sidecar 的架构字段跨版本兼容——旧 sidecar 缺字段时按"该字段引入时的默认值"解读，
  而不是静默放行；见 [CLI 参考](docs/reference/cli.md)）

---

## 阶段十五: 前沿技术探索 ⏭️

> **优先级**: P4 (持续进行) | **预计时间**: 持续 | **预计工作量**: 不定

### 目标

研究和实现前沿技术, 保持项目的技术领先性和创新性.

### 任务清单

#### 15.1 Long Context 支持

- [x] 实现 RoPE Scaling (NTK-aware, YaRN)
- [x] 集成 ALiBi (Attention with Linear Biases)
- [x] **探索 StreamingLLM** (attention-sink 流式掩码切片: `build_streamingllm_mask` 前 k 恒 attend + 滚动 window, CPU parity——sink/window 全覆盖 === 稠密 causal; 见 [docs/guides/streaming_llm.md](docs/guides/streaming_llm.md))
- [x] **研究 Infinite Attention**（压缩记忆研究切片: `InfiniMemory` 状态 `[d_k,d_v]`+`z` 经 `elu+1` 累积过去 KV, 查询检索 `φ(q)ᵀM/φ(q)ᵀz` 即线性注意力加权平均, `sigmoid(β)` 门控与因果点积融合; CPU parity——空记忆检索为 0、`β→+∞`===稠密 causal/full、检索===线性注意力参考、状态与上下文长度无关、可微; 见 [docs/guides/infinite.md](docs/guides/infinite.md)）

#### 15.2 Sparse Attention

- [x] 实现 Sliding Window Attention
- [x] **实现 Block Sparse Attention** (块稀疏掩码切片: `build_block_sparse_mask` local window + global + random 块, `mask_to_additive`, CPU parity 不变量——window+global 全覆盖 === 稠密 causal; 见 [docs/guides/block_sparse.md](docs/guides/block_sparse.md))
- [x] **研究 Longformer-style Attention** (dilated sliding-window 掩码切片: `build_longformer_mask` dilation 旋钮 + global, `dilation=1`+无 global === 普通滑窗 parity, 稀释掩码是稠密窗口子集; 见 [docs/guides/longformer.md](docs/guides/longformer.md))
- [x] **探索 BigBird Attention** (global + window + random 块掩码: `build_bigbird_mask` 委托 block-sparse 工具, global 全覆盖 === 稠密 parity, random 种子可复现且加覆盖; 见 [docs/guides/big_bird.md](docs/guides/big_bird.md))
- [x] **统一稀疏注意力 dispatcher**（`build_sparse_attention_mask(kind, ...)` 按名选择；见 [docs/guides/sparse_attention.md](docs/guides/sparse_attention.md)）
- [x] **稀疏方案可作为模型选项**（`ModelConfig.attn_sparse` 接入 `DecoderModel` forward 自动构造掩码，全 coverage 稀疏 === 稠密 parity；见 [docs/guides/sparse_attention.md](docs/guides/sparse_attention.md)）
- [x] **稀疏方案的 save/load 持久化**（`attn_sparse` 随 HF 配置往返，经 `hf_publisher`/`get_config_mapping`/`hf_loader`，重载后 forward 逐位一致，避免稀疏模型重载退化为稠密；见 [docs/guides/sparse_attention.md](docs/guides/sparse_attention.md)）
- [x] **稀疏方案支持 KV-cache 解码**（自动掩码按有效 key 历史长度生成 `[Sq,Sk]`，sink+window 真正约束累积 past keys；eager 长程生成端到端、稀疏 decode ≠ 稠密、全 coverage decode === 稠密；见 [docs/guides/sparse_attention.md](docs/guides/sparse_attention.md)）
- [x] **稀疏方案支持 batched/paged 服务**（`ContinuousBatchingEngine` 把 sink+window pattern 折进 `run_attn_mask`，生产服务路径不再静默退化为稠密；同权重下稀疏 prefill ≠ 稠密、全 coverage === 稠密；见 [docs/guides/sparse_attention.md](docs/guides/sparse_attention.md)）
- [x] **服务端稀疏掩码缓存**（pattern 掩码构建一次并缓存，键控 scheme+k_len，不再每 decode 步重算 `[k_len,k_len]` 布尔掩码，且落在 `self.device` 避免设备不匹配；见 [docs/guides/sparse_attention.md](docs/guides/sparse_attention.md)）
- [x] **稀疏方案后端兼容性守卫**（`attn_sparse` + `attn_impl=flash_attn` 构造时抛 `NotImplementedError`，避免 flash 忽略掩码导致静默稠密；mha/mla 经 sdpa 正常支持；见 [docs/guides/sparse_attention.md](docs/guides/sparse_attention.md)）

#### 15.3 高效微调技术

- [x] 实现 LoRA (Low-Rank Adaptation)
- [x] 实现 QLoRA (Quantized LoRA)
- [x] 实现 AdaLoRA (Adaptive LoRA) — 基础切片 (SVD 形式 + QR 正交化 + 正交正则化 + mask hook, T3 #40) + 剪枝切片 (importance scoring + prune_to_rank + update_budget + prune_adalora helper, T3 #41) + trainer 集成切片 (AdaLoRAGradientEMA tracker + AdaLoRAPruningCallback + TrainingConfig 九个 opt-in 字段 + LanguageModelingTask.build_model 自动 apply_adalora + SFT/DPO 继承, T3 #42)
- [x] 实现 IA³ (T-Few) — 基础切片 (`IA3Linear` 乘性缩放包装器 + `ia3_l` 训练参数 + `apply_ia3` / `merge_ia3` / `unmerge_ia3` / `get_ia3_parameters` / `count_ia3_parameters` / `disable_ia3` / `enable_ia3` 模块级助手; 每层 `out_features` 训练参数, init 为 ones 保持恒等变换); trainer 集成切片待跟进 (单 config flag + `LanguageModelingTask.build_model` 自动 `apply_ia3`)
- [x] 实现 BitFit (Bias-Term Fine-Tuning) — 基础切片 (`apply_bitfit` 冻结所有参数 + 启用所有 `.bias` 后缀参数梯度 + 原始 `requires_grad` 快照 + `unapply_bitfit` / `get_bitfit_parameters` / `count_bitfit_parameters` /
  `is_bitfit_applied` 模块级助手; 无 wrapper、无新参数、无 scheduler — 最轻量级 PEFT 方法); trainer 集成切片 (`TrainingConfig` 两个 opt-in 字段 `use_bitfit` / `bitfit_target_modules` + `LanguageModelingTask.build_model` 自动
  `apply_bitfit` + SFT/DPO 继承, DPO 包装 policy 与 reference 双模型)
- [x] 实现 Adapter Layers (Houlsby 2019) — 基础切片 (`AdapterLinear` bottleneck 包装器, down Kaiming-init + activation + up zero-init; `apply_adapter` / `merge_adapter` / `unmerge_adapter` /
  `get_adapter_parameters` / `count_adapter_parameters` / `disable_adapter` / `enable_adapter` 模块级助手; 每层 `2*out*bottleneck + out + bottleneck` 训练参数); trainer 集成切片 (`TrainingConfig` 三个 opt-in 字段
  `use_adapter` / `adapter_bottleneck_dim` / `adapter_target_modules` + `LanguageModelingTask.build_model` 自动 `apply_adapter` + SFT/DPO 继承, DPO 包装 policy 与 reference 双模型)
- [x] 探索 Prefix Tuning / P-Tuning — 多 backend 切片完成: 基础切片 `MultiHeadAttention.forward(prefix_kv=...)` 接收 prefix K/V 拼接 + `FlashAttention.forward(prefix_kv=...)` (KV-cache 写之后、GQA repeat 之前拼接, dtype 自动
  cast 到 fp16/bf16) + `MultiLatentAttention.forward(prefix_kv=...)` (cache routing 之后、`_latent_attention` 之前拼接, `attn_mask` 的 S_k 轴扩展 `prefix_len` 个 1, linear `KVCache` 和 `PagedKVCache` 两条路径都支持) +
  `PrefixCapableAttention` Protocol + `PrefixTuningAttention` 包装器 (切换为 Protocol gate + 显式 `num_kv_heads`/`head_dim` 属性检查, 接受任何结构上合规的 base) (prefix_small + 两个 reparam MLP) + `apply_prefix_tuning` /
  `get_prefix_parameters` / `fold_reparameterization` 模块级助手; 训练切片 `TrainingConfig` 四个 opt-in 字段 (`use_prefix_tuning` / `prefix_tuning_len` / `prefix_reparam_hidden` / `prefix_target_modules`) +
  `LanguageModelingTask.build_model` 自动 `apply_prefix_tuning` + SFT/DPO 继承 (DPO 包装 policy 与 reference 双模型); cross-backend save/load round-trip 一致 — wrapper 类是 base-agnostic, MHA 训出的 prefix checkpoint
  可以直接 load 到 Flash 或 MLA 模型

#### 15.4 新型 MoE 架构

- [x] **研究 Expert Choice Routing**（负载均衡研究切片: 每专家选它 top-k 个 token, 结构性保证每专家恰 `k` 个、不丢 token; `expert_choice_assignment`/`_weights`/`_output` + softmax-per-expert 权重 + scatter-add 组合; CPU parity——选中===gate top_k、每专家恰 k、组合===加权和参考、可微; 见 [docs/guides/expert_choice.md](docs/guides/expert_choice.md)）
- [x] **实现 Soft MoE**（slot 软路由研究切片: 每 slot 沿 token softmax 归一化 `D[e,s,t]` 做 token 加权输入 + 按同一 D 遣回; 结构性 slot 均衡 `Σ_t D==1`、无 hard top-k/不丢 token、全链路可微; `dispatch_weights`/`soft_moe_output`; CPU parity——均衡、输出===逐 slot 加权和参考、可微; 见 [docs/guides/soft_moe.md](docs/guides/soft_moe.md)）
- [x] **优化 Expert Load Balancing**（SWITCH/ST-MoE 辅助负载均衡损失研究切片: `f_i`=每专家 token 占比, `P_i`=平均派发概率, `L_aux=aux_weight·E·Σ f_i P_i`; 均衡 gate 损失 < 全押一个专家, `f`/`P` 归一到 1、可微、`aux_weight` 线性缩放; 见 [docs/guides/load_balance.md](docs/guides/load_balance.md)）
- [x] **探索 Dynamic Expert Selection**（置信度驱动自适应专家数研究切片: `top-1(p)>=阈值`→`min_experts`, 否则 `max_experts`; 对 top max 专家排一次名、保留前 k_t 并重归一化; 全链路可微; CPU parity——计数档位、权重和 1、输出===重归一化加权和参考、可微; 见 [docs/guides/dynamic_selection.md](docs/guides/dynamic_selection.md)）
- [x] 实现 Soft MoE
- [x] 探索 Dynamic Expert Selection
- [x] 优化 Expert Load Balancing

#### 15.5 高级分布式训练

- [x] FSDP — config + `wrap_model_for_training()` 已实现
- [x] Tensor Parallelism — `parallel_strategy=tp`, `apply_tensor_parallel` (column/row 并行, fused-QKV 分片, vocab-parallel lm_head + logits all-gather, 全量 state-dict gather/scatter checkpoint, 数值恒等 parity 测试)
- [x] TP + 数据并行 2D — `tp_size < world_size`: 行主序 `[DP][TP]` 网格 (TP 组连续), 引擎按 DP 组切分数据, step 边界 `allreduce_dp_grads` (AVG) 平均 DP 组梯度; 2x2 / 2x3 / 4x2 网格 parity + 4/6-GPU 真实引擎 e2e 全绿
- [x] Pipeline Parallelism — `parallel_strategy='pp'`: 按 `transformer_blocks` 切分 stage (stage 0 = embedding + 首块, 末 stage = final_norm + lm_head), `ScheduleGPipe` 驱动, 纯 pipeline 两进程 CPU/gloo bit-exact parity + 引擎 e2e 训练/保存/恢复; 强制 FP32 + LM-only 拒绝
- [x] PP + 数据并行 2D — `pp_size < world_size`: 行主序 `[DP][PP]` 网格 (PP 组连续), 引擎按 DP 组切分数据, step 边界 `allreduce_pp_dp_grads` (AVG) 平均 DP 组梯度, loss 按 PP 组 broadcast (`group_src`); 2x2 网格 bit-parity + 4 进程 CPU/gloo 引擎 e2e 全绿 + 状态字典跨 4 rank 逐位一致
- [x] 集成 DeepSpeed ZeRO (Stage 2/3) — Stage-1 与 Stage-2 均已落地并验证；
      Stage-3 未做。

  ```text
  - Stage-1：原生 `ZeroOptimizer`，优化器状态分片 + 参数 all-gather。
  - Stage-2：`zero_stage: 2`，逐参数 `all_reduce(AVG)` 归约后丢弃非 owned
  梯度；CPU/gloo 与 2×GPU NCCL 双后端均与全量优化器 bit-exact 对比通过。
  - 设计与两处实测修正见 [ADR-014](docs/adr/014-zero-stage-2-activation-sharding.md)。
  - Stage-3（参数分片 + 重算）设计与风险见
  [ADR-015](docs/adr/015-zero-stage-3-parameter-sharding.md)，需先评审其
  侵入 `DecoderModel.forward` 的边界问题。
  - 走原生实现、**不引入 DeepSpeed 依赖**，因此本项不是「加载 DeepSpeed
  checkpoint」的二进制兼容集成，而是语义对齐。
  ```

- [x] 3D Parallelism (DP + PP + TP) — `parallel_strategy='3d'`

#### 15.6 文档与社区

- [x] 使用 MkDocs 生成 API 文档网站
- [x] 创建互动式 Jupyter 教程 (notebooks/quick_start.ipynb)
- [ ] 发布技术博客和论文解读
- [ ] 建立社区论坛 (Discord/GitHub Discussions)

---

## 实施原则

### 迭代式开发

- 每个阶段完成后都有可用的功能增量
- 快速原型, 快速验证, 快速迭代

### 用户价值优先

- 优先开发对用户价值最高的功能
- 根据社区反馈动态调整优先级

### 质量保证

- 所有新功能必须有对应的单元测试
- 保持测试覆盖率 > 80%
- 每个 PR 必须通过 CI/CD 检查

### 技术债务管理

- 定期进行代码重构和清理
- 及时更新依赖和安全补丁
- 保持代码库的可维护性

---

## 版本历史

- **v0.0.7** (2026-07-30): PEFT 8 方法全完成 + registry + 服务化集成; FSDP 完成; Export registry + ONNX + TorchScript 完成; HF Hub 发布完成; 混合精度量化 + GPTQ CLI; DVC 数据版本控制; Speculative Decoding; 预训练 preset/dedup/DVC 闭环; 测试增长至 1900+
- **v0.0.6** (2026-06-10): 路线图与实现对齐 (流式/safetensors/FSDP/Paged Attn partial), 测试 608, `tests/support/` 架构
- **v0.0.5** (2026-03-26): Paged Attention, Prefix Caching, PPO Trainer, PTQ, Checkpoint System, HuggingFace 兼容性, ONNX 导出, Priority Scheduler, TensorBoard
- **v0.0.4** (2026-01-07): Gradient Checkpointing, E2E Pipeline, OpenAI Chat API, Batch Inference, 测试数 337
- **v0.0.3** (2026-01-05): 同步路线图与实际状态, 修复 train.py 任务注册, 更新测试计数
- **v0.0.2** (2025-12-21): 全面更新路线图, 添加 10-15 阶段的详细规划
- **v0.0.1** (2024): 初始版本, 完成 1-9 阶段的基础建设

---

> 💡 **提示**: 路线图会根据项目进展和社区反馈持续更新. 如有建议或问题, 请在 [GitHub Discussions](https://github.com/pplmx/llm/discussions) 中讨论.
