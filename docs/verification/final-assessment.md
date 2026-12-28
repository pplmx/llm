# 最终评估：四目标的完成边界

**日期**: 2026-12-11
**状态**: 无法按字面完成；已交付可验证的最大安全子集
**基线**: `a2684c81` + 本轮改动（提交前）

## 结论

四个目标作为一个整体**不可满足**，不是「还没做完」：

1. **删除一半代码**与**不破坏任何功能**在保留公开 API、entry point、CLI、文档和测试的前提下互相矛盾。
   模块级审计 0 个死模块；symbol 级只有 2 个死符号 / 4 SLOC（0.010%）；50% 必须移除
   `training`/`core`/`serving` 等已记录功能域。
2. **100x** 在可测的 MoE 热路径上成立（99–105x），在 paged kernel / engine 上是 1.4–12x，
   在整仓库/整 serving 上不成立；把局部结果写成全局 100x 会是不实陈述。
3. **每个已修 Bug 都转成性质测试**是开放集合：542 条记录中 295 条已性质化（其中 51/51 guards + 244 条转换；404 tests），
   317 条是已有行为/回归测试及未归类的剩余记录，30 条无行为测试可定位；剩余项不是「跑一个生成器」能安全覆盖的。
4. **所有隐含不变量**同样是开放集合：已审计 120 条（68 proved、38 tested、14 fixed），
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

- `just test`: 最近全量 **6108 passed, 6 skipped, 1 xfailed**（1605.21s，含 GPU/heavy/e2e；首次运行被主机 OOM 以 exit 137 终止，复跑通过）
- `just check` / `just ruff` / `just docs` / `just test-doc`: 全绿
- `tests/property` 404 passed；`tests/verification` 176 passed
- `check_bug_property_registry.py` / `dead_code_audit.py` / `symbol_dead_code_audit.py`: exit 0

## 若要真正完成，需要先做出的选择

1) 允许删除 feature（明确删哪些包/API/测试/文档），才可能接近 50%；
2) 把 100x 的目标限定到具体 benchmark/硬件/路径，或接受局部加速；
3) 把「每个 Bug」「所有不变量」限定为一份可枚举清单（例如 guards + 指定模块），
   否则它们是不可穷尽的开放集合；
4) 继续探索时把新 guard/修复提交（当前 `just verify-guards` 已在 clean 树上跑过 **46/46 RED**；新增 IA3 guard 47 需提交后才能全量复验，已先手工 mutation 验证 RED）。

在以上前提未改变前，继续增加局部测试/优化不会改变整体可完成性。

## Round-10 探索补充

- 在 clean 树上运行完整 `just verify-guards`：**46/46 guards RED**，此前「未提交导致无法全量复验」的限制已解除。
- 结构性重复扫描：`src/llm` 原有 10 组函数体近似重复（24 个定义 / 311 行）；本轮已把 `lm_task`/`reward_task`
  的重复 `build_scheduler` 合并为 `build_scheduler_from_training_config`，降到 **9 组 / 22 个定义 / 228 行**
  （约 0.57% src）。即使全部合并也不足 1%，无法支撑「删一半」。
- 剩余 `.item()` 共 140 处，集中在 training metrics/logging、quantization 校准、evaluation 聚合；
  默认训练/服务路径没有发现第二个「每 token 一次同步」的 100x 级病态热点。
- 51/51 guards 现已全部有性质/回归测试映射；IA3 的 DEF-8 与 pipeline loss 的 DEF-9 均由覆盖率审计发现并修复。

## 范围决定（2026-12-12）

Lead 决定把本轮以**可验证交付**收口，而不是宣称四个字面目标已完成：

- 纳入验收：51/51 guards 的性质/回归覆盖；542 条记录中的 295 条性质化；120 条不变量（68 proved、38 tested、14 fixed、0 open）；当前性能结果与全量门禁。
- 明确不纳入本轮验收：剩余 217 条 example-guard、30 条 unclassified、coverage matrix 的 partial 域、整仓库 100x、删除 50% 功能域。
- 理由：这些剩余项要么是不可枚举开放集合，要么与“不破坏任何功能”矛盾；继续增加局部测试不会改变整体可完成性。
- 因此 timeline 的 100% 表示“本轮可验证交付的计划已完成”，不表示四个字面目标已完成；目标仍保持 blocked，等待用户放宽前提。
