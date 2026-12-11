# Symbol 级死代码审计报告

**状态**: 审计完成。审计判定 **2 个确定死 symbol（4 SLOC，占当时 src SLOC 的 0.010%）**；
审计进行期间，工作区里另一个并行 agent 已把这两个 symbol 从 `src/` 删除（未提交，diff 见 §4.1），
删除后相关定向测试 49 个通过。**当前工作区脚本输出：0 个确定死 symbol、0 SLOC；疑似 5 个（9 SLOC）。**
本报告只做审计与影响分析，本 agent 未执行任何删除、未改 `src/`/`tests/`/现有文档、未 commit。

**日期**: 2026-12-11
**基线提交**: `a2684c818ecb611df410c1b029edce0b69c8cc47` + 工作区
**复现**: `uv run --frozen python scripts/symbol_dead_code_audit.py`（`--json` / `--detail` /
`--modules` / `--top N`；退出码 0）
**写权限**: 仅 `docs/verification/symbol-dead-code.md` + `scripts/symbol_dead_code_audit.py`。

---

## 1. 结论（TL;DR）

### 1.1 审计判定（第一次扫描的快照）

| 指标               | 值                                                             |
| ------------------ | -------------------------------------------------------------- |
| 源模块             | 235                                                            |
| src raw / SLOC     | 54,399 / 39,929                                                |
| 顶层 symbol        | 1,196（class 268 · function 605 · constant 322 · typealias 1） |
| public / private   | 798 / 398                                                      |
| 从契约根可达（活） | 1,189                                                          |
| **确定死**         | **2 个 / 5 raw / 4 SLOC**                                      |
| 确定死占 src SLOC  | **0.010%**（4 / 39,929）                                       |
| 疑似（不可判死）   | 5 个 / 9 SLOC                                                  |

判定死的 2 个：

| symbol         | 基线文件:行                                  | 类型              | raw / SLOC |
| -------------- | -------------------------------------------- | ----------------- | ---------- |
| `_StatusTimer` | `src/llm/serving/metrics.py:52-55`（基线）   | class（Protocol） | 4 / 3      |
| `_BaseConfig`  | `src/llm/quantization/_policy.py:24`（基线） | typealias         | 1 / 1      |

### 1.2 当前工作区状态（并发 agent 已删除上述 2 个 symbol）

| 指标               | 值                                                                                                               |
| ------------------ | ---------------------------------------------------------------------------------------------------------------- |
| src raw / SLOC     | 54,386 / 39,923（最近一次；并行编辑会 ±10 行）                                                                   |
| 顶层 symbol        | 1,194（class 267 · function 605 · constant 322 · typealias 0）                                                   |
| 从契约根可达（活） | 1,189                                                                                                            |
| **当前确定死**     | **0 个 / 0 SLOC**                                                                                                |
| 当前疑似           | 5 个 / 9 SLOC                                                                                                    |
| 删除后定向验证     | `tests/serving/test_metrics.py` + `tests/quantization/test_layer_policy.py`：49 passed；两文件 `ruff check` 通过 |

**结论**：审计在 1,196 个顶层 symbol 中只找到 4 SLOC 可证明死代码；这两个 symbol 已被并行删除，
当前树为 0 死。仓库 4,600+ 个测试、110 个 mkdocstrings 模块页、67 个模块的 `__all__`、9 条
entry point 与 11 个注册 task 把几乎所有 symbol 钉住。symbol 级同样无法支撑「删除一半代码库」
（可安全删除上限 4 SLOC = 0.010%）。

---

## 2. 方法与口径

### 2.1 扫描对象

- `src/llm/**/*.py` 的**顶层**定义：`def` / `async def` / `class` / 模块级 `Assign` /
  `AnnAssign` / `type` alias；不扫类方法、嵌套函数（任务口径为顶层 symbol）。
- 每个 symbol 的 span 为「首个 decorator 行 → `end_lineno`」；`SLOC` 为 span 内非空且首字符
  非 `#` 的行（docstring 计入）。不重复统计嵌套定义；函数/类 span 内的嵌套函数算外层实现。

### 2.2 引用来源与判定

| 证据                                              | 采集方式                                                                                                                                                      | 判定                                   |
| ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------- |
| 同模块引用                                        | AST `Name(Load)`；函数局部名/参数/import 别名做作用域屏蔽；`global` 声明的变量不当作局部                                                                      | 边（owner → target）                   |
| 跨模块 import                                     | `from m import sym`、`import m as alias` + `alias.sym`、相对导入                                                                                              | 边；模块顶层 import 直接作为根         |
| `__all__`                                         | 模块级 `__all__ = [...]` / `+=` 的字符串                                                                                                                      | 根（公开导出面）                       |
| entry point                                       | `pyproject.toml` 的 `[project.entry-points.*]` / `[project.scripts]` 的 `module:attr`                                                                         | 根                                     |
| registry / 路由 decorator                         | `@register_*`、`@*.register`、`@router.get/post/...`、`@app.command`、`@pytest.fixture` 等                                                                    | 根（框架在 import 时登记）             |
| 测试                                              | 导入、`module.symbol`、`getattr`、`monkeypatch.setattr("llm.mod.sym", ...)` 为强引用；字符串字面量为弱引用                                                    | 强引用为根；弱引用只让 symbol 成为疑似 |
| 文档                                              | `::: llm.module`（mkdocstrings 自动列出 public 成员，`mkdocs.yml:85` 的 `filters: ["!^_"]` 排除私有）；`llm.mod.sym` 限定引用为强引用；反引号裸标识符为弱引用 | 强引用为根；弱引用为疑似               |
| examples / scripts / configs / .github / Justfile | 同测试的 AST + 文本扫描                                                                                                                                       | 强引用为根                             |
| 动态                                              | `getattr(module, "name")` 字面量、`pkgutil.walk_packages` safe-globals 的 `nn.Module` 发现、dotted 字符串                                                     | 根/动态标记（保守）                    |
| 字符串                                            | src/tests/docs/scripts 中等于 symbol 名的字符串、dotted `llm.mod.sym`                                                                                         | 弱引用（`suspect`，不判死）            |

### 2.3 三级分类

- **活（alive）**：从根集沿 symbol 引用图可达。根 = 运行时顶层 import、`__all__`、entry point、
  registry/路由 decorator、测试/示例强引用、文档显式引用与 `::: llm.mod` 自动文档、模块顶层
  执行代码的引用。
- **确定死（dead）**：不可达，且 **(a)** 非公开（名字以下划线开头）、**(b)** 不在 `__all__`、
  **(c)** 无 registry/路由 decorator、**(d)** 无任何字符串/文档/反射弱引用、**(e)** 无动态标记。
- **疑似（suspect）**：不可达但命中 (a)–(e) 任一：公开名（外部可能 import）、弱引用、动态发现。
  疑似**不进入**可安全删除清单。

### 2.4 针对误判的防护（本轮实际修过的坑）

- 函数内局部变量、参数、局部 import 都做遮蔽；否则 `_sources_registered` 这类会被误判死。
- `global` 声明的变量不当作局部：修掉了 `_sources_registered` / `_SAFE_GLOBALS_REGISTERED`
  的假阳性。
- `:::` 自动文档会 root public 符号；私有符号被 `filters: ["!^_"]` 排除。
- FastAPI `@router.post` / Typer `@app.command` 等 decorator 作为注册根，否则
  `_completion_stream_generator` 等会被误判死。
- `getattr(module, "name")`、monkeypatch dotted 字符串作为强引用；裸字符串只降级为疑似。
- 审计报告自身 `docs/verification/symbol-dead-code.md` 不参与扫描，避免输出反向影响输入。

---

## 3. 原始数字（脚本输出）

### 3.1 审计快照（2 个死 symbol 仍在时）

```text
source modules : 235
src raw / SLOC : 54,399 / 39,929
top-level symbols: 1,196 {'class': 268, 'constant': 322, 'function': 605, 'typealias': 1}
  public/private : 798 / 398
  alive         : 1,189
  dead          : 2   (5 raw / 4 SLOC = 0.010% of src SLOC)
  suspect       : 5   (9 SLOC; weak/public/dynamic evidence)
```

### 3.2 当前工作区（并发删除之后）

> 精确行数以运行时输出为准：并行 agent 仍在改 `src/`，本块是最近一次运行的值，±10 行内漂移。

```text
source modules : 235
src raw / SLOC : 54,386 / 39,923
top-level symbols: 1,194 {'class': 267, 'constant': 322, 'function': 605, 'typealias': 0}
  public/private : 798 / 396
  alive         : 1,189
  dead          : 0   (0 raw / 0 SLOC = 0.000% of src SLOC)
  suspect       : 5   (9 SLOC)
```

死代码按类型（审计快照）：class 1（`_StatusTimer`）+ typealias 1（`_BaseConfig`）；无 function、
无常量。

---

## 4. 候选逐条核验

### 4.1 确定死（审计快照 2 个；现已被并行删除）

#### `_StatusTimer` — 基线 `src/llm/serving/metrics.py:52-55`（4 raw / 3 SLOC）

```python
class _StatusTimer(Protocol):
    """Minimal timer protocol returned by :meth:`ServingMetrics.request_timer`."""

    def set_status(self, status: int) -> None: ...
```

审计证据（删除前）：

- 全仓 grep（`src/`、`tests/`、`docs/`、`examples/`、`scripts/`、`configs/`、`Justfile`、
  `pyproject.toml`）只有定义行，无任何 import/属性/字符串引用。
- 不在 `metrics.py:225` 的 `__all__ = ["METRICS", "ServingMetrics"]` 中。
- 私有名；被 mkdocstrings `filters: ["!^_"]` 排除，无文档页覆盖。
- 无 decorator、无动态标记。
- `ServingMetrics.request_timer` 实际返回 `_RequestTimer`（基线 `metrics.py:210`），不是该
  Protocol；Protocol 只剩注释性 docstring。
- 删除需一并删除基线 `metrics.py:41` 的 `from typing import Protocol`（该文件仅此处使用）。

**当前状态**：工作区 diff 已删除该 class 与 `Protocol` import；`tests/serving/test_metrics.py`
（与 `test_layer_policy.py` 合计 49 个测试）通过，`ruff check` 两文件通过。

#### `_BaseConfig` — 基线 `src/llm/quantization/_policy.py:24`（1 raw / 1 SLOC）

```python
type _BaseConfig = Any  # type: ignore[misc]
```

审计证据（删除前）：

- 全仓 grep 只有定义行；无 import/属性/字符串引用。
- 不在任何 `__all__`；私有名；无文档页；无 decorator/动态标记。
- 注释声称「Type variable used by `resolve_layer_policies[T]`」，但
  `_policy.py:119` 的定义是裸 `def resolve_layer_policies[T](...)`，未引用 `_BaseConfig`，
  注释与代码不一致。
- 删除需一并删除基线 `_policy.py:19` 的 `from typing import Any`（该文件仅此别名使用 `Any`）。

**当前状态**：工作区 diff 已删除该别名与 `Any` import；定向测试（`test_layer_policy.py`）
通过，`ruff check` 通过。

> 说明：上述两个删除由**并行 agent** 在工作区完成（未提交），不是本审计执行；本审计只做判定
> 与影响分析。`git diff` 的删除内容与本报告建议的补丁逐行一致。

### 4.2 疑似（5 个，均不可判死；当前仍在）

| symbol             | 位置                                    | SLOC | 疑似原因                                                                                        |
| ------------------ | --------------------------------------- | ---- | ----------------------------------------------------------------------------------------------- |
| `is_quantized`     | `src/llm/export/gguf/spec.py:213-215`   | 3    | 公开名、src 零引用；不在 `__all__`、无测试/文档，但公开名有外部 import 风险                     |
| `supports_pruning` | `src/llm/quantization/prune.py:145-147` | 3    | 公开名、src 零引用；无测试/文档；同样有外部 API 风险                                            |
| `NUMBER`           | `src/llm/serving/json_grammar.py:67`    | 1    | 公开常量、src 零引用；同文件 `_NUMBER_STATES` 使用 `NUM_*` 而非 `NUMBER`                        |
| `logger`           | `src/llm/checkpoint/manager.py:47`      | 1    | 模块级 `logger` 未被本模块使用（类内用 `self.logger`）；有 9 条其他模块字符串 `"logger"` 弱引用 |
| `__version__`      | `src/llm/evaluation/__init__.py:3`      | 1    | 公开版本常量；弱引用来自 `llm.__version__` 字符串（`llm` 的版本不属于该模块）                   |

这 5 个不进入可安全删除清单：公开符号即使当前无引用，也可能是用户 import 的接口；按任务口径
「不把公开 API/文档化符号误判为死」，只能停在疑似。

### 4.3 活性 sanity check（防误判反向验证）

抽查 3 个已知被使用的私有符号，脚本均判活：

- `llm.serving.api._log_server_config`：被测试 monkeypatch 字符串
  `"llm.serving.api._log_server_config"` 强引用。
- `llm.data.sources._build_local_source`：`pyproject.toml` 的
  `[project.entry-points."llm.data_sources"] local = "...:_build_local_source"`。
- `llm.runtime.plugins._load_one`：被同模块 `load_entry_point_registry` /
  `load_entry_point_hooks` 调用。

反向验证：删掉的 2 个 symbol 恰好是审计判定的全部死代码，删除后 49 个定向测试通过且 ruff 干净，
与「低风险、零调用」判定一致。

---

## 5. 最高置信候选的删除影响分析（本审计未执行删除）

### 5.1 `_StatusTimer`（已由并行 agent 删除；审计建议一致）

- 删除范围：基线 `src/llm/serving/metrics.py:52-55` + `:41` 的 `Protocol` import。
- 受影响测试/文档：无直接引用；`tests/serving/test_metrics.py` 测 `ServingMetrics` 行为，
  `docs/api/serving.md` 的 `::: llm.serving.metrics` 因 `!^_` 不展示私有 Protocol。
- 删除后验证（已实际跑）：`uv run --frozen pytest tests/serving/test_metrics.py
  tests/quantization/test_layer_policy.py -q` → **49 passed**；两文件 `ruff check` 通过。
- 风险：极低；唯一注意是 `Protocol` import 连带清理（line 41）。

### 5.2 `_BaseConfig`（已由并行 agent 删除；审计建议一致）

- 删除范围：基线 `src/llm/quantization/_policy.py:24` + `:19` 的 `Any` import。
- 受影响测试/文档：无直接引用；`tests/quantization/test_layer_policy.py` 覆盖
  `resolve_layer_policies` 行为，不引用该别名；`docs/api/quantization.md` 不展示私有别名。
- 删除后验证：同上 49 passed、ruff 通过。
- 风险：极低；注释与函数签名不一致的问题随删除消失。

### 5.3 `is_quantized`（当前仍在；公开符号，仅建议评估）

- 删除范围：`src/llm/export/gguf/spec.py:213-215`（3 SLOC）。
- 受影响测试/文档：无直接引用；`tests/export/test_gguf_*.py` 不调用它；文档没有
  `::: llm.export.gguf.spec` 页。
- 删除后应跑：`uv run --frozen pytest tests/export -q`、`just docs`、`just check`。
- 风险：**中**。它是 public 名（无前导下划线），虽不在 `__all__` / 文档中，外部代码可能
  `from llm.export.gguf.spec import is_quantized`。在「不破坏任何已记录功能」前提下不应删除；
  若产品决定收缩公开面，应先 deprecate。
- 同级别候选 `supports_pruning`（`src/llm/quantization/prune.py:145-147`，3 SLOC）结论相同。

---

## 6. 可安全删除清单与占比

### 6.1 审计判定（历史快照，现已被并行删除）

| #        | symbol         | 基线位置                             | kind      | raw   | SLOC  | 置信度 |
| -------- | -------------- | ------------------------------------ | --------- | ----- | ----- | ------ |
| 1        | `_StatusTimer` | `src/llm/serving/metrics.py:52-55`   | class     | 4     | 3     | 高     |
| 2        | `_BaseConfig`  | `src/llm/quantization/_policy.py:24` | typealias | 1     | 1     | 高     |
| **合计** |                |                                      |           | **5** | **4** |        |

- 占审计时 `src/llm` SLOC：**4 / 39,929 = 0.010%**；占 raw：5 / 54,399 = 0.009%。
- 当前工作区：0 个确定死 / 0 SLOC；上面 2 项已不存在。
- 若把 5 个疑似也计入：13 SLOC = 0.033%，但它们是公开符号，不满足「不破坏任何已记录功能」
  前提，不能计入安全删除。

---

## 7. 限制与风险点

1. **动态/反射无法静态证明**：`getattr` 动态名字、`globals()`、registry 运行时拼接键、第三方
   插件、用户代码 import 私有符号、模块 `__getattr__` 等，都可能让「零引用」symbol 实际被
   使用。脚本用「字符串弱引用 → 疑似」「动态检测 → 疑似」兜底，仍不能把「确定死」提升为
   数学证明。
2. **只审计顶层 symbol**：类方法、嵌套函数、`__slots__`、dataclass 字段等不在范围内；
   0 死不代表「仓库内部零冗余」。
3. **公开符号不判死**：`is_quantized` / `supports_pruning` / `NUMBER` / `logger` /
   `__version__` 归为疑似，尽管内部零引用；这是有意的保守选择。
4. **快照与并发修改**：并行 agent 在审计期间修改了 `src/`（包括删除本轮 2 个候选、以及
   `kv_cache.py`、`moe.py`、`paged_attention/*`、`sampling.py` 等改动）。脚本每次输出
   `source tree hash`；报告引用两个快照：审计快照 `raw=54,399 / SLOC=39,929`，当前快照
   `raw=54,386 / SLOC=39,923`；数字会随并行改动轻微漂移。
5. **未跑全量测试**：按要求不做全量 `just test`；§5.1/§5.2 的 49 passed 只覆盖
   `tests/serving/test_metrics.py` + `tests/quantization/test_layer_policy.py`，不是删除影响的
   穷尽验证；完整验证仍应由 lead 的全量门槛完成。
6. **文档扫描是文本级**：`::: llm.mod` 依赖 mkdocstrings 默认 public 成员语义与
   `filters: ["!^_"]`（`mkdocs.yml:85`）；配置变化会影响根集，需要重跑脚本。

---

## 8. 复现

```bash
# 完整审计（退出码 0）
uv run --frozen python scripts/symbol_dead_code_audit.py

# 机器可读（dead/suspect 明细 + 证据计数）
uv run --frozen python scripts/symbol_dead_code_audit.py --json

# 死/疑似候选的逐条证据
uv run --frozen python scripts/symbol_dead_code_audit.py --detail

# 按模块汇总 dead/suspect 数
uv run --frozen python scripts/symbol_dead_code_audit.py --modules
```

脚本仅使用标准库（`ast` / `tomllib` / `pathlib` / `re` / `json` / `argparse` / `hashlib`），
无网络、无第三方依赖；`uv run --frozen` 下退出码 0。

---

## 9. 结论

- 审计判定：2 个确定死 symbol，4 SLOC，占 **0.010%** src SLOC；疑似 5 个（9 SLOC）。
- 当前工作区：这两个 symbol 已被并行 agent 删除，脚本输出 0 dead / 0 SLOC；5 个疑似保留。
- 与模块级审计（[dead-code.md](dead-code.md)：0 个死模块）一致：本仓库契约密度极高，
  死代码不是可观的删除来源。
- 若目标是「删除一半代码库」：symbol 级可安全删除上限 0.010%，远不足以支撑；模块级报告已
  证明需要删除 `training + core + serving` 等已文档化功能域。
- 建议：只把本次 2 个已删 symbol 作为小型清理项；公开零引用符号
  （`is_quantized` / `supports_pruning` / `NUMBER` / `logger`）需要产品/兼容性决策，
  不属于「不破坏任何东西」的安全删除。
