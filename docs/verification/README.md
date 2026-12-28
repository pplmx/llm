# 四目标工程验证索引

本目录是「极限提速 / 极简重构 / 属性测试 / 形式化验证」四条交付流的证据入口。
目录整体通过 `mkdocs.yml` 的 `exclude_docs: verification/*` 归档，不进入发布站点；
每个结论都必须能由本目录中的命令复算，不能只靠叙述。

**日期**: 2026-12-11
**基线**: `a2684c81` + 本轮改动（提交前）

| 目标              | 结论                                                                                                                                                                                               | 证据                                                                      | 适用边界                                                           |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| 100x 提速         | MoE 路由热路径 **99–105x**；2 层 MoE decoder 训练步 **107–110x**；paged kernel decode **6.2–6.8x** / prefill **1.5–2.4x**；engine decode step **1.41–1.43x**，prefill step **633→51.5 ms（~12x）** | [performance.md](performance.md)                                          | 单卡 A100、fp32/fp16；均为热点/内核结果，不是整仓库 100x           |
| 删除一半代码      | **不可行**：模块级可证明死代码 0 行；symbol 级仅 2 个/4 SLOC（已删除）；安全删除上限 0.00%                                                                                                         | [dead-code.md](dead-code.md) / [symbol-dead-code.md](symbol-dead-code.md) | 保留公开 API、entry point、CLI、文档、测试的「不破坏任何东西」前提 |
| 已修 Bug 属性测试 | **542** 条记录；**240** 条性质化（51/51 guards + 189 转换；335 tests）；mutation baseline 155 RED / 8 skipped（运行时 6 个源未提交；新增 guard 手工 RED）                                          | [fixed-bugs.md](fixed-bugs.md)                                            | 272 条已有 example-guard、30 条无测试可定位；未硬说成已覆盖        |
| 完成度/差距       | 字面目标 vs 已交付的边界；最终判定见 [final-assessment.md](final-assessment.md)                                                                                                                    | [gap-analysis.md](gap-analysis.md)                                        | 见报告；不把局部结果写成全局                                       |
| 隐含不变量        | **120** 条不变量；**68** proved（29 条穷举/有限枚举）、38 tested、14 counterexample→fixed（DEF-1..10）、0 open、0 unproven；**176** tests                                                          | [invariants.md](invariants.md)                                            | 见报告逐条状态；穷举是有限模型上的证明，不是任意规模               |

## 复现

```bash
# 100x：旧/新两侧同进程 A/B，输出 parity 与中位数
uv run --frozen python scripts/benchmark_moe.py --device cuda --tokens 512 2048 8192 --warmup 2 --reps 5
uv run --frozen python scripts/benchmark_moe.py --device cuda --tokens 4096 --warmup 2 --reps 5 --e2e

# 删除一半：模块级 + symbol 级静态引用/契约审计（均退出 0）
uv run --frozen python scripts/dead_code_audit.py
uv run --frozen python scripts/symbol_dead_code_audit.py

# paged attention decode 内核 A/B
uv run --frozen python scripts/benchmark_paged_attention.py --device cuda --batch-sizes 1 8 32 --seq-lens 512 1024 --warmup 2 --reps 5

# 属性测试：全量清单复算 + 新增测试
uv run --frozen python tests/property/inventory.py --stats
uv run --frozen pytest tests/property -q

# 不变量：穷举 checker + 性质测试
uv run --frozen pytest tests/verification -q
```

## 负结果也要记录

- 「删除一半」不是被跳过，而是被证伪：235 个模块全部至少有一类强契约（运行时 import、entry
  point、直接测试、已发布文档、example），根因与逐条候选见 `dead-code.md` §3/§4。
- 「100x」不是全局宣称：同一实现在 512 tokens 只有 18–20x，CPU 只有 2–4x。100x 来自消除
  GPU 上 O(tokens × top_k) 次 `.item()` 同步的结构性原因，换到没有该结构的路径就不成立。
- 形式化报告区分 `proved` / `tested` / `counterexample` / `unproven`；抽样测试不写成证明。

## 门禁结果（2026-12-11 本机）

| 命令                                                                     | 结果                                                                                                                            |
| ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------- |
| `just check` / `just ruff`                                               | 通过：lockfile、ruff format/check（869 files）、`ty check src/llm/ scripts/`、examples compile；`just ruff` 无文件改动          |
| `just docs`                                                              | 通过：mkdocs `--strict`，11.75s                                                                                                 |
| `just test-doc`                                                          | 4 passed, 2 skipped                                                                                                             |
| `just test-fast`                                                         | 本轮未单独复跑；`just test` 覆盖同一 CPU-clean 集合并含 GPU/heavy/e2e                                                           |
| `just test`                                                              | **6108 passed, 6 skipped, 1 xfailed**（1605.21s；全量 marker，含 GPU/heavy/e2e；首次运行被主机 OOM 以 exit 137 终止，复跑通过） |
| `uv run pytest tests/property -q`                                        | 232 passed                                                                                                                      |
| `uv run pytest tests/verification -q`                                    | 176 passed                                                                                                                      |
| `uv run python scripts/check_bug_property_registry.py`                   | exit 0（registry is consistent）                                                                                                |
| `uv run python scripts/dead_code_audit.py` / `symbol_dead_code_audit.py` | 均 exit 0（模块级 0 dead；symbol 级当前 0 dead / 5 疑似）                                                                       |
| `uv run python tests/property/mutation_harness.py`                       | 155 RED / 8 skipped（运行时 6 个源文件未提交；3 条新 guard 手工 RED），exit 0                                                   |
