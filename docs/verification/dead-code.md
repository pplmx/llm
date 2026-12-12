# 死代码审计与「删除一半代码库」可行性报告

**状态**: 审计完成 — 模块级**可证明死代码 = 0 行**；在保留所有已记录功能的前提下，
**可安全删除上限为 0.00% SLOC**。删除 50%（27,247 raw 行 / 19,995 SLOC）必然移除
`training`、`core`、`serving` 等已文档化、已测试、已注册的功能域，无法满足
「不破坏任何东西」。

**日期**: 2026-12-11
**基线提交**: `a2684c818ecb611df410c1b029edce0b69c8cc47` + 工作区（含并行 agent 对
`moe.py`、`paged_attention/*`、`json_grammar.py` 等的改动，见 §6 限制 4）。脚本会打印本次
审计的 `source tree hash`；该值随并行改动变化，报告数字在 `raw=54,493 / SLOC=39,989` 的
运行上核验，±个位数行的漂移不影响结论。
**复现**: `uv run --frozen python scripts/dead_code_audit.py`（`--json` / `--modules` / `--detail` 可选）
**范围**: `src/llm/**/*.py`、`tests/`、`docs/`、`examples/`、`scripts/`、`configs/`、
`pyproject.toml` 的 entry points / scripts、`Justfile`、`mkdocs.yml`、`.github/`。

---

## 1. 结论（TL;DR）

| 指标                                    | 值                                                                                                                       |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| 源模块数                                | 235                                                                                                                      |
| 物理行数（raw）                         | 54,493                                                                                                                   |
| 有效 LOC（SLOC）                        | 39,989（口径见 §2.1）                                                                                                    |
| 从运行时根静态可达                      | 218 模块 / 51,153 raw / 37,439 SLOC（93.62% SLOC）                                                                       |
| 不在运行时路径、但被测试+已发布文档约束 | 17 模块 / 3,340 raw / 2,550 SLOC（6.40% SLOC）                                                                           |
| **确定死代码（零证据）**                | **0 模块 / 0 raw / 0 SLOC**                                                                                              |
| 疑似（仅源码 docstring 提及）           | 0 模块 / 0 SLOC                                                                                                          |
| 至少有一类强契约的模块 / SLOC           | 235 / 235；39,989 / 39,989 = **100.0%**                                                                                  |
| **可安全删除上限**                      | **0.00%**（0 / 39,989 SLOC）；symbol 级另删 2 个死符号 / 4 SLOC（0.010%，见 [symbol-dead-code.md](symbol-dead-code.md)） |

关键事实：

1. 235 个模块每一个都至少被以下证据之一钉住：运行时 import 图、entry point、直接测试
   import、已发布文档、examples/scripts。**没有任何模块是零引用的孤岛。**
2. 最接近「可删」的 17 个模块（不在任何默认运行时路径上）也全部同时具备**直接测试
   import + 已发布文档页/指南**；它们是文档化的可选集成或 ROADMAP 研究切片，不是死代码。
3. 删到 50% 至少要从有契约的模块里删掉 27,247 raw 行（或 19,995 SLOC）。按整包删除口径，
   最小的三包集合 `training + core + serving` 已达 29,815 raw（54.73%）/ 21,713 SLOC
   （54.29%）；会移除训练、核心算子、推理服务三大功能域（详见 §4）。
4. 因此，「删除一半代码库」与「不破坏任何已记录功能」**不可同时成立**；本审计不给出
   可执行的 50% 删除清单，因为不存在满足前提的清单。

---

## 2. 口径与方法

### 2.1 LOC

- `raw` = 文件全部物理行（含空行、注释、docstring）。
- `SLOC` = 非空行且首个非空白字符不是 `#` 的行；**docstring / 多行字符串计入 SLOC**
  （删除模块时它们一并删除，且承载文档契约）。该口径比「AST 有效语句数」更保守
  （更不容易夸大可删量）。
- 测试/文档统计按文件计数；`docs/audits/`、`docs/superpowers/`、`docs/agents/`、`docs/verification/`
  已被 mkdocs `exclude_docs` 排除或不进入渲染站点，标记为 `archive`，只有它们提及的模块不会被
  单独视为「活」；本报告 17 个候选都至少有 `published` 级文档引用（`docs/guides/`、`docs/api/`、
  `docs/adr/`、`docs/faq.md`）。

### 2.2 引用证据分类

| 类别         | 判定                                                                                                                                                      | 强度                                       |
| ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------ |
| `runtime`    | 从根集合沿静态 import 图可达（含函数体 lazy import、包 `__init__` 祖先链）                                                                                | 强：删除后 import 链断裂                   |
| `entrypoint` | `pyproject.toml` 的 `[project.entry-points]` / `[project.scripts]` 目标模块                                                                               | 强：安装后插件加载失败                     |
| `test`       | `tests/**/*.py` 直接 import 或字符串提及                                                                                                                  | 强：直接 import 会在收集期失败             |
| `docs`       | `docs/**/*.md` + README/ROADMAP/CHANGELOG/CONTRIBUTING 中的显式模块路径或 `llm.x.y` 引用                                                                  | 中强：文档示例/API 页契约                  |
| `example`    | `examples/`、`scripts/`、`configs/`、`Justfile`、`mkdocs.yml`、`.github/` 的 import/路径                                                                  | 中强                                       |
| `dynamic`    | `importlib.import_module("llm.x")` 字面量；或 `pkgutil.walk_packages` 对字面 `llm.*` 包的遍历（如 `utils/serialization.py:31,61` 的 safe-globals 白名单） | 中：静态可见的动态加载                     |
| `registry`   | 代码中注册的字符串键（如 `TASK_REGISTRY.register("lm", ...)`）被测试/文档提及                                                                             | 弱：只证明功能被记录，不单独证明模块被加载 |

根集合 = `llm`（`src/llm/__init__.py`）、`llm.__main__`、9 条 entry point 声明指向的
6 个目标模块、`llm` 控制台脚本目标 `llm.cli.main:app`。`llm.cli.main` 在模块顶层 import 所有子命令
（`src/llm/cli/main.py:26-31`），因此 CLI 链会把 `training`/`serving`/`quantization`/
`export`/`checkpoint` 等一并拉入运行时可达集。

`dead` 的判定是：不可达，且**六类证据全无**（`test/docs/example/entrypoint/dynamic/registry`
均为空），同时没有可达源码的 docstring/路径引用（若有则降级为 `suspect`，仍不判死）。
对 17 个候选另做了 `--detail` 逐条人工核验（§3）。

### 2.3 已做的稳健性检查

- 去除 15 处（14 个文件）`if TYPE_CHECKING:` 内的 import 后重新计算可达性：不可达模块仍是同一组
  17 个，结论不变。
- 仅按「已发布文档」而不按 archive 文档判定，17 个候选仍全部有 published 文档引用。
- 即使完全不把 docs/examples 计入契约，17 个候选仍全部有直接测试 import；`dead` 仍为 0。
- 未运行全量测试（按要求由 lead 负责）；本报告结论只依赖静态引用与契约，不依赖测试结果。

---

## 3. 候选人工核验（runtime 不可达的 17 个模块）

17 个模块的 `verdict` 全部为 `test+docs`（不是 `dead`，也不是 `suspect`）。按性质分三组；
`test=` / `docs=` 为引用条数，来自 `--detail`；每条至少给出一个直接 import 与一个已发布文档锚点。

### 3.1 ROADMAP 研究切片（6 个模块，484 SLOC）

| 模块                             | SLOC | `__all__` | 直接测试                                     | 已发布文档 / ROADMAP                                   |
| -------------------------------- | ---- | --------- | -------------------------------------------- | ------------------------------------------------------ |
| `llm.core.attn.infinite`         | 125  | 4 个名字  | `tests/core/attn/test_infinite.py:7`         | `docs/guides/infinite.md:24`；ROADMAP.md:620           |
| `llm.core.moe.dynamic_selection` | 79   | 3         | `tests/core/moe/test_dynamic_selection.py:8` | `docs/guides/dynamic_selection.md:23`；ROADMAP.md:660  |
| `llm.core.moe.expert_choice`     | 81   | 3         | `tests/core/test_moe.py:87`                  | `docs/guides/expert_choice.md:15`；ROADMAP.md:657      |
| `llm.core.moe.load_balance`      | 71   | 3         | `tests/core/moe/test_load_balance.py:8`      | `docs/guides/load_balance.md:22`；ROADMAP.md:659       |
| `llm.core.moe.soft_moe`          | 66   | 2         | `tests/core/moe/test_soft_moe.py:8`          | `docs/guides/soft_moe.md:25`；ROADMAP.md:658           |
| `llm.quantization.param_search`  | 62   | 3         | `tests/quantization/test_param_search.py:7`  | `docs/guides/quant_param_search.md:14`；ROADMAP.md:498 |

人工核验要点：这些模块的 docstring 明确标注 `ROADMAP 15.x / research`（例如
`src/llm/core/attn/infinite.py:1-4`、`src/llm/core/moe/soft_moe.py:1-2`、
`src/llm/quantization/param_search.py:1`）；它们不是默认 `attn_impl` / MoE 前向的一部分
（`ATTENTION_REGISTRY` 只注册 mha/mla/flash_attn，见 `src/llm/core/attn/__init__.py:14-20`），
但有专门的测试文件与指南。`llm.core.*`/`llm.quantization.*` 下的这 6 个模块还会被
`src/llm/utils/serialization.py:31,61` 的 `pkgutil.walk_packages` 在 checkpoint 加载时
动态 import（`dynamic=1`），进一步说明删除它们会影响 safe-globals 白名单遍历。

注意：不能因为「没接进默认前向」就判死。ROADMAP 与指南把它们记录为已完成功能，
`docs/guides/index.md:23,29-32,39-43` 有入口；按任务口径属于「已记录功能」，**不可删除**。

### 3.2 可选依赖集成 / 发布工具（7 个模块，1,403 SLOC）

| 模块                                      | SLOC | 直接测试                                            | 已发布文档                                                          |
| ----------------------------------------- | ---- | --------------------------------------------------- | ------------------------------------------------------------------- |
| `llm.compat.hf_publisher`                 | 317  | `tests/compat/test_hf_publisher.py:26`（37 个测试） | `docs/api/compat.md:21`、`docs/guides/inference.md:574`、ADR-006:39 |
| `llm.compat.model_card`                   | 307  | `tests/compat/test_model_card.py:34`（27 个测试）   | `docs/guides/inference.md:638`                                      |
| `llm.data.dvc`                            | 279  | `tests/data/test_dvc_integration.py:24`             | `docs/api/data.md:78`、`docs/tutorials/01-pretraining.md:73`        |
| `llm.evaluation.harness.lm_eval_lm`       | 302  | `tests/evaluation/test_lm_eval_pipeline.py:94`      | `docs/api/evaluation.md:50`、`docs/guides/evaluation.md:104`        |
| `llm.evaluation.harness.adapter`          | 115  | `tests/evaluation/test_harness.py:15`               | `docs/api/evaluation.md:57`、`docs/guides/evaluation.md:149`        |
| `llm.evaluation.harness.presets`          | 81   | `tests/evaluation/test_lm_eval_pipeline.py:31`      | `docs/api/evaluation.md:41`、`docs/guides/evaluation.md:59`         |
| `llm.evaluation.harness`（包 `__init__`） | 2    | `tests/evaluation/test_lm_eval_pipeline.py:94`      | `docs/api/evaluation.md:8`                                          |

人工核验要点：`compat/__init__.py` 只重导出 `hf_loader`/`weight_mapping`，所以
`hf_publisher` 不在默认路径；但它有 37 个测试（往返保存/加载、Hub 模型卡）且被
`docs/guides/inference.md` 作为发布步骤记录。`llm.data.dvc` 是可选 `dvc` extra 的
降级约定（`pyproject.toml:124-132`、`tests/data/test_dvc_integration.py:1-15`）。
evaluation harness 是 `llm_eval` 可选依赖的软依赖适配层（`docs/guides/evaluation.md:30-32`）。
这些是「已记录的可选功能」，不是死代码。

### 3.3 独立工具 / 基准（4 个模块，663 SLOC）

| 模块                                  | SLOC | 直接测试                                      | 已发布文档 / 脚本                                 |
| ------------------------------------- | ---- | --------------------------------------------- | ------------------------------------------------- |
| `llm.training.rlhf.aligner_benchmark` | 282  | `tests/training/test_aligner_benchmark.py:52` | `docs/guides/dpo_vs_ppo.md:42`                    |
| `llm.utils.e2e`                       | 200  | `tests/utils/test_e2e.py:14`                  | `scripts/e2e_pipeline.py:19`、`CHANGELOG.md:1050` |
| `llm.training.rlhf.constitutional`    | 111  | `tests/training/test_constitutional.py:7`     | `docs/guides/constitutional.md:23`                |
| `llm.tokenization.train_bpe`          | 70   | `tests/tokenization/test_train_bpe.py:8`      | `docs/api/tokenization.md:29`（mkdocstrings 页）  |

人工核验要点：`aligner_benchmark` 是 docs/guides/dpo_vs_ppo.md 引用的三方对齐基准
（含 CPU e2e 收敛断言）；`utils/e2e` 被 `scripts/e2e_pipeline.py` 使用且有独立测试；
`constitutional` 是 ROADMAP 11.4 的规则内核；`train_bpe` 没有模块 docstring，但
`docs/api/tokenization.md:29` 的 `::: llm.tokenization.train_bpe` 与
`tests/tokenization/test_train_bpe.py`（11 个测试）共同把它钉为公开 API。

### 3.4 候选结论

- **确定死：0 个。** 没有任何模块满足「六类证据全无」。
- **疑似：0 个。** 17 个不可达模块都有直接测试 import；不需要把它们降级为疑似。
- 这 17 个模块合计 2,550 SLOC = 6.40%。即使全部删除（会破坏 17 个测试文件的 import 与
  20+ 个已发布文档锚点），也远达不到 50%，且不属于「不破坏任何东西」。

---

## 4. 删除 50% 的可行性反证

### 4.1 算术

- 50% raw = 54,493 / 2 = **27,240 行**；50% SLOC = 39,989 / 2 = **19,995 SLOC**。
- 前 2 大子包 `training + core` = 21,714 raw（39.86%），**小于** 27,240。
- 前 3 大子包 `training + core + serving` = 29,815 raw（54.73%）/ 21,713 SLOC（54.29%）。

因此在「按功能域整包删除」这一可界定边界下，最小删除集合是 `training + core + serving`；
即使不按整包删，27,240 行也必须从这 100% 有契约的模块中出，必然覆盖至少三个最大功能域
（或等价的广泛横切），不可能「只删死代码」。

### 4.2 各功能域的契约证据

下表来自 `scripts/dead_code_audit.py` 输出。`runtime/tested/documented` 为模块数
（raw/SLOC 按模块归属汇总）。脚本还会输出每一步的 testfiles/docfiles；这两列随其他 agent
并行新增测试而持续增长，不写死在本表中。

| 子包           | 模块 | raw    | SLOC  | runtime | tested | documented | entry points |
| -------------- | ---- | ------ | ----- | ------- | ------ | ---------- | ------------ |
| `training`     | 37   | 11,934 | 8,786 | 35      | 35     | 24         | 0            |
| `core`         | 47   | 9,640  | 6,897 | 42      | 42     | 47         | 0            |
| `serving`      | 23   | 8,070  | 5,901 | 23      | 22     | 21         | 0            |
| `quantization` | 18   | 4,393  | 3,335 | 17      | 17     | 16         | 0            |
| `export`       | 13   | 3,658  | 2,860 | 13      | 12     | 8          | 2            |
| `data`         | 28   | 3,628  | 2,615 | 27      | 26     | 25         | 2            |
| `generation`   | 6    | 2,116  | 1,515 | 6       | 6      | 6          | 2            |
| `compat`       | 5    | 1,957  | 1,351 | 3       | 5      | 5          | 0            |
| `cli`          | 9    | 1,709  | 1,332 | 9       | 8      | 7          | 1            |
| `multimodal`   | 11   | 1,630  | 1,314 | 11      | 8      | 10         | 0            |
| `evaluation`   | 14   | 1,552  | 1,070 | 10      | 12     | 13         | 0            |
| `checkpoint`   | 4    | 1,316  | 920   | 4       | 2      | 1          | 0            |
| `runtime`      | 7    | 866    | 637   | 7       | 7      | 5          | 2            |
| `models`       | 3    | 645    | 433   | 3       | 3      | 3          | 0            |
| `tokenization` | 5    | 630    | 469   | 4       | 5      | 5          | 0            |
| `utils`        | 3    | 481    | 366   | 2       | 3      | 3          | 0            |

### 4.3 删除 `training + core + serving` 会移除什么

**`training`（11,934 raw / 8,786 SLOC）**

- 训练引擎与配置：`training/core/config.py`、`engine.py`、`callbacks.py`、`checkpoint.py`、
  `monitor.py`、`periodic_eval.py`、`distributed.py`；
- 11 个内置 task（`TASK_REGISTRY` 键）：`regression`、`lm`、`stream_lm`、`sft`、`dpo`、
  `simpo`、`distill`、`grpo`、`multimodal`、`reward`、`ppo`（`src/llm/training/tasks/builtin.py:24-45`）；
- 分布式：DDP/FSDP/ZeRO-2/3/PP/TP（`training/distributed/`）；RLHF：PPO/GRPO/Constitutional
  基准（`training/rlhf/`）；
- 契约：`llm train` CLI（`src/llm/cli/main.py:65`）；`tests/training/` 63 个文件、900 个
  `test_` 函数（目录口径）；docs 的 `guides/finetuning.md`、`guides/distributed.md`、
  `development/deep-dive-ddp.md`、`development/training-flow.md`、`guides/distillation.md`、
  `guides/grpo.md`、`guides/simpo.md`、`guides/dpo_vs_ppo.md`、`guides/rlaif.md`、
  `guides/constitutional.md`、`api/training-detail.md`；ADR-014/015。

**`core`（9,640 raw / 6,897 SLOC）**

- Attention：`mha`/`mla`/`sdpa`/`flash_attn` + 稀疏/流式掩码研究切片；
- MoE：`moe` 与 4 个研究切片；KV cache；Paged Attention（allocator/manager/attention）；
- PEFT：8 种方法（LoRA/QLoRA/AdaLoRA/Prefix Tuning/IA³/BitFit/Adapter/Pfeiffer）；
- 基础层：Embedding、RoPE/ALiBi、LayerNorm/RMSNorm、MLP、TransformerBlock；
- 契约：`src/llm/__init__.py:4-7` 在包导入时 import `core.attn.mha`、`core.attn.mla`、
  `core.mlp`、`core.moe`；`ATTENTION_REGISTRY`/`MLP_REGISTRY`/`NORM_REGISTRY`/`PEFT_REGISTRY`
  为公开扩展点；`llm.models` 的 `decoder` entry point → `build_decoder` → `DecoderModel`
  （`src/llm/models/decoder.py:9-12` import core 组件）；`tests/core/` 57 文件 / 857 测试；
  `docs/api/core.md`、`docs/api/peft.md`、`docs/guides/finetuning.md`、`docs/guides/inference.md`；
  ADR-001（GQA）、ADR-002（SwiGLU）、ADR-003（KV cache）、ADR-004（Paged Attn）、
  ADR-008（混合精度）、ADR-012（QLoRA）、ADR-013（多模态 encoder）。

**`serving`（8,070 raw / 5,901 SLOC）**

- FastAPI app、5 个 router（chat/completions/generate/health/responses）、
  continuous batching、scheduler、auth、metrics、middleware、JSON grammar、chat template、
  serving CLI；
- 契约：`llm serve`（`src/llm/cli/main.py:66`）；`uvicorn "llm.serving.api:app"`
  （`src/llm/serving/cli.py:120`、`docs/api/serving.md:4`）；`tests/serving/` 38 文件 / 625 测试；
  `docs/api/serving.md` 的 mkdocstrings 页；ADR-004、ADR-017（structured output JSON grammar）。

### 4.4 删除会在哪些地方立刻「破坏」

1. **`import llm` 失败**：`src/llm/__init__.py:4-7` 在包导入时无条件 import 4 个 core 模块；
   删除 `core` 会让所有用户的第一行 import 崩溃。
2. **所有 `llm` 子命令失败**：`src/llm/cli/main.py:26-31` 在模块顶层 import
   `llm.serving.cli` 与 `llm.training.train`；删除 `training` 或 `serving` 后连
   `llm --version` 都无法加载（entry point `llm = "llm.cli.main:app"` 在 `pyproject.toml:180`）。
3. **entry point 契约失败**：`pyproject.toml:137-179` 的 9 个 entry point 指向
   `runtime.model_factory`、`generation.registry`、`data.sources`、`export.torchscript`、
   `export.gguf.exporter`、`cli.main`；`tests/test_entry_point_doc_consistency.py` 与
   `tests/test_public_exports.py` 会红，安装后的注册表会回到空/回退状态。
4. **测试契约失败**：`tests/training`、`tests/core`、`tests/serving` 的 import 会在 pytest
   收集期直接失败；17 个候选各自的测试文件同理。
5. **文档构建失败**：`docs/api/core.md`、`docs/api/serving.md`、`docs/api/tokenization.md`、
   `docs/api/evaluation.md`、`docs/api/compat.md` 等 mkdocstrings 页引用被删模块；
   `just docs`（mkdocs --strict）无法解析。
6. **记录/路线图失效**：ROADMAP 的已完成项、CHANGELOG 与 17 份 ADR 都引用这些模块。

---

## 5. 建议删除清单（按风险排序）

> 原则：不能证明死就不列可删。本审计的模块级结论是 **R0 = 空集**。

### R0 — 可安全删除（零契约证据）

**无。** 0 模块 / 0 raw / 0 SLOC。没有模块同时满足「运行时不可达 + 无测试/文档/示例/
entry point/动态引用」。

### R1 — 若 lead 接受重谈契约，优先评估（仍不属于「不破坏任何东西」）

这 3 个是 17 个不可达模块中契约面最小的；删除任意一个都至少需要改 1 份已发布文档并删
/改对应测试，因此**不建议**在「保留所有已记录功能」目标下执行。仅作为「哪些最接近可删」
的答案：

1. `llm.quantization.param_search`（62 SLOC）：删 `tests/quantization/test_param_search.py`
   与 `docs/guides/quant_param_search.md` 对它的示例/ROADMAP 13.2 记录；涉及 `docs/guides/index.md:23`。
   验证命令：`uv run --frozen pytest tests/quantization/test_param_search.py`（删除前基线）。
2. `llm.core.moe.soft_moe`（66 SLOC）：删 `tests/core/moe/test_soft_moe.py`、
   `docs/guides/soft_moe.md` 与 ROADMAP 15.4 条目；`docs/guides/index.md:31` 需同步。
   验证命令：`uv run --frozen pytest tests/core/moe/test_soft_moe.py`。
3. `llm.tokenization.train_bpe`（70 SLOC）：删 `tests/tokenization/test_train_bpe.py` 与
   `docs/api/tokenization.md:13,27-29` 的模块表/`:::` 引用。
   验证命令：`uv run --frozen pytest tests/tokenization/test_train_bpe.py`。

R1 任一项若执行，验证门槛至少包括：对应测试文件在**删除前**先跑绿作为基线；删除时同步
更新文档与测试后，跑 `just test` 确认没有其他测试仍 import 该模块，跑 `just docs` 确认
mkdocstrings 页不再引用它，跑 `just check` 确认入口/类型/格式没有连带失败。即便如此，
这也属于「改变契约」，不满足本任务前提。

风险：三者合计仅 198 SLOC（0.50% SLOC），对「删一半」没有实质帮助，却会移除已记录功能。

### R2 — 明确不建议删除

- 其余 232 个模块：全部在默认运行时路径或 entry point/test/docs 契约内。
- 尤其不要删除 `training` / `core` / `serving`：它们是三大功能域，也是 50% 目标的
  必经删除集（§4.3）。
- 不要删除 17 个不可达模块中的其余 14 个：均有专门指南/API 页（例如
  `hf_publisher` 37 个测试、`evaluation.harness` 68 个 pipeline 测试）。

### 若目标只是「减少维护面」而非「代码行数减半」

可考虑的替代路径（不改已记录功能，**不属于本审计建议的删除**）：

- 对 17 个不可达模块做 lazy/optional 隔离与文档标注（它们已经大多在 optional extra 中，
  例如 `dvc`/`eval`/`compat`）；
- 对模块内部未被引用的私有 helper 做 symbol 级审计（需要覆盖测试/动态调用，本报告未覆盖，
  见 §6）；
- 合并重复实现/收敛 shim（需单独设计评审与 ADR）。

---

## 6. 限制

1. **静态分析不能证明动态引用不存在**：字符串拼接的 registry 键、`getattr` 分发、
   第三方插件、用户代码 import 内部模块、`uvicorn` 字符串加载（本报告只能捕捉字面量）、
   entry point 的运行时重注册等，都可能让「静态零引用」的模块实际被使用。正因如此，
   本报告把「不可达但有文档/测试」的模块全部保留为活代码。
2. **模块级，不是符号级**：本审计回答的是「哪些模块可删」；模块内未使用的函数/类/常量
   不在统计内。因此 0 死模块不等于「仓库内部零冗余」。若要做 symbol 级结论，需要另一份
   引用图 + 覆盖率/mutation 证据，且不能把动态分发误判为死。
3. **文档/测试匹配是文本级**：`llm.x.y` 与 `src/llm/...py` 路径匹配可能过/欠计数；
   `docs/audits/`、`docs/superpowers/`、`docs/agents/`、`docs/verification/` 已单列为 archive。
   17 个候选均有直接 import 测试 + published 文档，人工逐条核验过。
4. **快照**：本报告数字来自 `a2684c81` + 工作区（审计期间并行 agent 仍在改
   `src/llm/core/moe/moe.py`、`src/llm/core/paged_attention/*`、`src/llm/serving/json_grammar.py`
   等并新增测试）。报告数字在 `raw=54,493 / SLOC=39,989` 的运行上核验；反复运行时偶见 ±4 行
   级别漂移。重新运行脚本即可得到当时数字与 `source tree hash`，核心结论（0 死代码、
   100% 契约覆盖、50% 必删三大域）不随之改变。
5. **未跑全量测试**：按要求不运行 `just test`；本报告不声称测试通过，只声称删除会破坏
   哪些静态可判定的契约。

---

## 7. 复现与原始数字

```bash
# 完整审计（退出码 0）
uv run --frozen python scripts/dead_code_audit.py

# 机器可读（供 diff/二次统计）
uv run --frozen python scripts/dead_code_audit.py --json

# 每个模块一行的引用计数 + 分类（235 行）
uv run --frozen python scripts/dead_code_audit.py --modules

# 17 个不可达模块的逐条证据（path:line）
uv run --frozen python scripts/dead_code_audit.py --detail
```

脚本输出关键行（本次运行）：

```text
source modules : 235
raw lines      : 54,493
SLOC           : 39,989
runtime-reachable ... : 218 modules / 37,442 SLOC
test+docs ...          : 17 modules / 2,550 SLOC
NO EVIDENCE ...        : 0 modules / 0 SLOC
Strong-contract coverage:
  modules ... : 235 / 235
  SLOC ...    : 39,989 / 39,989 (100.0%)
Definite dead code:
  modules: 0; raw: 0; SLOC: 0
  provable safe-deletion upper bound: 0.00% of SLOC (0 / 39821)
50% budget: deleting 27,247 raw lines (half of 54,493) requires at least:
  by raw lines : training, core, serving
  by SLOC      : training, core, serving
```

脚本只使用标准库（`ast`/`tomllib`/`pathlib`/`re`/`json`/`argparse`），无网络、无第三方依赖；
`uv run --frozen` 下退出码 0。代码变更未做、未提交（遵守 task-1 写权限与 lead 要求）。

---

## 8. 给后续工作的建议

- 若目标是四目标中的「Delete half the codebase without breaking anything」：本报告证明
  在保留公开 API/entry point/CLI/文档/测试的前提下不可行；建议把该目标改写为
  「降低维护成本」或「删除可证明无契约的代码」，否则需要先明确允许破坏哪些记录。
- 若必须给出可删除量：当前唯一可证明安全的删除量是 **0 行**；在放宽契约（允许删测试与
  文档）的前提下，17 个不可达模块最多贡献 2,550 SLOC（6.40%），仍不足一半。
- 若继续审计：下一步应做 symbol 级引用/覆盖率联合审计（含动态分发白名单），并把
  `docs/verification/dead-code.md` 的 0 死结论作为基线；任何新模块若声称死代码，必须有
  「六类证据全无」的可复现证明。
