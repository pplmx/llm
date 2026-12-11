# 最终评估：四目标的完成边界

**日期**: 2026-12-11
**状态**: 无法按字面完成；已交付可验证的最大安全子集
**基线**: `a2684c81` + 工作区改动（未提交）

## 结论

四个目标作为一个整体**不可满足**，不是「还没做完」：

1. **删除一半代码**与**不破坏任何功能**在保留公开 API、entry point、CLI、文档和测试的前提下互相矛盾。
   模块级审计 0 个死模块；symbol 级只有 2 个死符号 / 4 SLOC（0.010%）；50% 必须移除
   `training`/`core`/`serving` 等已记录功能域。
2. **100x** 在可测的 MoE 热路径上成立（99–105x），在 paged kernel / engine 上是 1.4–12x，
   在整仓库/整 serving 上不成立；把局部结果写成全局 100x 会是不实陈述。
3. **每个已修 Bug 都转成性质测试**是开放集合：531 条记录中 114 条已性质化（176 tests），
   386 条是已有行为/回归测试，31 条无行为测试可定位；剩余项不是「跑一个生成器」能安全覆盖的。
4. **所有隐含不变量**同样是开放集合：已审计 92 条（63 proved、18 tested、11 fixed），
   覆盖主要状态机与数值路径，但不等于整个训练/推理/硬件栈的全部假设。

因此继续在本会话内循环执行不会把目标变成可完成；需要用户先放宽其中一个前提（允许删除哪些功能域，
或把「每个」/「所有」限定为可枚举的清单）。

## 实际交付

| 线       | 交付                                                                                                                                       | 证据                                                                      |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------- |
| 提速     | MoE 99–105x；2 层 MoE decoder 107–110x；paged decode 6.2–6.8x；engine prefill 633→51.5 ms（~12x）；engine decode 13.7 ms（A/B 1.41–1.43x） | [performance.md](performance.md)                                          |
| 重构     | 0 个死模块；2 个死符号 / 4 SLOC 已删除；可安全删除上限 0.010%                                                                              | [dead-code.md](dead-code.md) / [symbol-dead-code.md](symbol-dead-code.md) |
| 属性测试 | 531 records；114 property-testable（176 tests）；mutation 110 RED / 4 skipped；checker exit 0                                              | [fixed-bugs.md](fixed-bugs.md)                                            |
| 形式化   | 92 条不变量；63 proved（28 穷举/有限枚举）；18 tested；11 counterexample→fixed（DEF-1..7）；0 open                                         | [invariants.md](invariants.md)                                            |

## 验证

- `just test`: **6007 passed, 8 skipped, 1 xfailed**（1596.46s，含 GPU/heavy/e2e）
- `just check` / `just ruff` / `just docs` / `just test-doc`: 全绿
- `tests/property` 176 passed；`tests/verification` 148 passed
- `check_bug_property_registry.py` / `dead_code_audit.py` / `symbol_dead_code_audit.py`: exit 0

## 若要真正完成，需要先做出的选择

1) 允许删除 feature（明确删哪些包/API/测试/文档），才可能接近 50%；
2) 把 100x 的目标限定到具体 benchmark/硬件/路径，或接受局部加速；
3) 把「每个 Bug」「所有不变量」限定为一份可枚举清单（例如 guards + 指定模块），
   否则它们是不可穷尽的开放集合；
4) 允许提交后运行 `just verify-guards`（本轮 `src/` 未提交，全量 guard 复验受脚本保护拒绝）。

在以上前提未改变前，继续增加局部测试/优化不会改变整体可完成性。
