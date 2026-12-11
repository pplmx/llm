# MoE 路由热路径性能报告（100x 目标）

**状态**: 实测通过 — 在本报告定义的 MoE 热路径上三次运行测得 **99–105x**（8192 tokens
前向+反向；中位 104.7x，两次 ≥100x），2 层 MoE decoder 训练步两次运行测得 **107–110x**；
paged attention 纯 decode 内核三次运行 **6.22–6.78x**（B=32/S=1024）。不是「整个仓库 100x」，
适用范围见 §5。

**日期**: 2026-12-11
**基线提交**: `a2684c81`（改动前 `main`）
**改动**: `src/llm/core/moe/moe.py`（路由向量化）、`scripts/benchmark_moe.py`（A/B 基准）

---

## 1. 指标与基线定义

目标「Make this 100x faster」中的 *this* 必须可测量，否则 100x 没有意义。本报告把 it 定义为：

| 场景       | 指标                                                                 | 基线                                                      |
| ---------- | -------------------------------------------------------------------- | --------------------------------------------------------- |
| MoE 层训练 | 一次 forward + backward 的墙钟时间（中位数）                         | 旧实现：逐 token 双循环 + 每 (token, slot) 一次 `.item()` |
| MoE 层推理 | 一次 `torch.no_grad()` forward 的墙钟时间（中位数）                  | 同上                                                      |
| 端到端训练 | 2 层 MoE decoder（hidden 256，tokens=4096）单训练步 forward+backward | 同上，经 `TransformerBlock` 调用                          |

**基线来源**：`scripts/benchmark_moe.py` 内嵌改动前 `MoE.forward` 的逐字副本（标注提交
`a2684c81`）。这样 A/B 两侧在同一进程、同一权重、同一输入、同一台机器上测量，不依赖
checkout 旧提交，也不受两次运行之间时钟/负载漂移影响。

**成对判据**：同一组随机权重与输入下，旧/新实现的输出与所有参数梯度必须**逐位相同**
（max diff = 0）。加速的前提是语义等价，而不是换了一个近似算法。

---

## 2. 环境

| 项          | 值                                                                                                         |
| ----------- | ---------------------------------------------------------------------------------------------------------- |
| GPU         | NVIDIA A100-SXM4-80GB（单卡；8 卡机器但基准只用 1 卡）                                                     |
| 驱动 / CUDA | 595.45.04 / CUDA 13.0                                                                                      |
| PyTorch     | 2.14.1+cu130                                                                                               |
| Python      | 3.14.5（`uv run --frozen`）                                                                                |
| OS          | Linux 5.15.0-191-generic x86_64                                                                            |
| CPU         | 128 逻辑核                                                                                                 |
| 精度        | float32，无 AMP                                                                                            |
| dropout     | 0.0（排除随机性，保持两次实现可逐位比较）                                                                  |
| 负载        | GPU 空闲；CPU 侧有测试任务，load average 约 6–20（GPU 计时用 `torch.cuda.synchronize`，不受 CPU 排队影响） |

测量协议：每个场景先 warmup 2 次，再重复 5 次，取**中位数**；CUDA 每次计时前后
`torch.cuda.synchronize`。两次独立运行（Run A / Run B）用于确认方向稳定，原始日志：

- `/tmp/moe_bench_v1.log`、`/tmp/moe_bench_v2.log`
- `/tmp/moe_bench_e2e_v1.log`、`/tmp/moe_bench_e2e_v2.log`

---

## 3. 结果

### 3.1 MoE 层（hidden=512，E=8，top_k=2）

| tokens | 模式      | Run A 旧 (ms) | Run A 新 (ms) |  Run A 加速 | Run B 旧 (ms) | Run B 新 (ms) |  Run B 加速 |
| -----: | --------- | ------------: | ------------: | ----------: | ------------: | ------------: | ----------: |
|    512 | inference |         28.66 |          2.62 |      10.93x |         28.09 |          2.60 |      10.80x |
|    512 | train     |        142.14 |          7.25 |      19.61x |        133.65 |          7.34 |      18.22x |
|   2048 | inference |        115.07 |          3.92 |      29.38x |        107.22 |          3.88 |      27.61x |
|   2048 | train     |        548.69 |         10.50 |      52.26x |        530.00 |          9.98 |      53.13x |
|   8192 | inference |        457.57 |          7.41 |      61.76x |        460.33 |          7.43 |      61.97x |
|   8192 | **train** |       2185.78 |         20.88 | **104.70x** |       2171.24 |         20.70 | **104.87x** |

第三次复测（只测 8192 tokens，GPU 空闲、CPU load average 约 20）：

| tokens | 模式      | 旧 (ms) | 新 (ms) |   加速 |
| -----: | --------- | ------: | ------: | -----: |
|   8192 | inference |  439.72 |    7.33 | 59.96x |
|   8192 | **train** | 2021.41 |   20.40 | 99.11x |

三次 train 运行的中位数为 **104.70x**，范围 **99.11–104.87x**：量级是结构决定的
（见 §4），±5% 的漂移来自主机负载/时钟，不改变结论，但也不宣称每次都 ≥100x。

### 3.2 端到端：2 层 MoE decoder 单训练步

配置：`hidden_size=256`、`num_layers=2`、`num_heads=8`、`batch=8`、`seq_len=512`
（每步 4096 tokens）、`mlp_impl="moe"`、`E=8`、`top_k=2`、dropout=0。

| 运行  | 旧 (ms) | 新 (ms) |    加速 |
| ----- | ------: | ------: | ------: |
| Run A | 2090.29 |   19.00 | 110.01x |
| Run B | 2123.30 |   19.82 | 107.10x |

同一运行里 4096 tokens 的单 MoE 层：Run A 1046.52 → 13.10 ms（79.92x），
Run B 1068.59 → 13.08 ms（81.71x）。decoder 的加速比高于单层，是因为两层 MoE 各自
消除了自己的逐 token 同步，而其余组件（embedding/attention/LM head）相对便宜。

### 3.3 对照：CPU（同一实现，16 核 cpuset）

| tokens | 模式      | 旧 (ms) | 新 (ms) |  加速 |
| -----: | --------- | ------: | ------: | ----: |
|    512 | train     |  112.40 |   50.46 | 2.23x |
|   2048 | train     |  408.87 |   99.77 | 4.10x |
|   2048 | inference |   81.14 |   32.29 | 2.51x |

CPU 上 `.item()` 不是设备同步，收益只来自去掉逐 token 的 Python/索引开销，因此只有
2–4x。**这个数字同样重要**：它说明 100x 来自 GPU 同步的消除，而不是某种普适的算法飞跃。

### 3.4 Paged attention 纯 decode 内核（第二轮）

第二个热点是 `paged_attention_forward` 的 gather：连续批处理每一步、每一层都对 batch 行做
Python 循环，每行调用一次 `seq_lens[b].item()`，再逐 block `torch.cat` 并 pad 到 batch 最大
长度。纯 decode（`query_len=1`）路径改为一次 advanced-indexing gather + mask：

| batch |  seq | Run 1 | Run 2 | Run 3 |   三次范围 |
| ----: | ---: | ----: | ----: | ----: | ---------: |
|     1 |  512 | 1.09x | 1.06x | 1.10x | 1.06–1.10x |
|     1 | 1024 | 1.50x | 1.45x | 1.49x | 1.45–1.50x |
|     8 |  512 | 4.39x | 4.29x | 4.25x | 4.25–4.39x |
|     8 | 1024 | 4.98x | 4.84x | 4.84x | 4.84–4.98x |
|    32 |  512 | 6.78x | 6.69x | 6.58x | 6.58–6.78x |
|    32 | 1024 | 6.46x | 6.37x | 6.22x | 6.22–6.46x |

配置：A100-SXM4-80GB、fp16、heads=32 / kv_heads=8 / head_dim=128 / block_size=16，表含
`-1` padding 与混合行长度；每次运行 warmup 2 + 5 次重复取中位数，旧/新输出 max|delta| = 0。
批大小越大收益越大，因为旧实现的 B+1 次同步和逐行 `cat` 被摊薄；batch=1 只有 1.1–1.5x。
这是**内核**加速，不含 engine 的 Python 调度、采样与投影；不能直接乘以整步延迟。

```bash
uv run --frozen python scripts/benchmark_paged_attention.py --device cuda --batch-sizes 1 8 32 --seq-lens 512 1024 --warmup 2 --reps 5
```

实现位于 `src/llm/core/paged_attention/attention.py` 的 `_paged_attention_gather`；decode 与
prefill 共用同一套 gather，mask 用广播生成（prefill 的 causal overlay 按 `query_lens` 逐行启用）。
回归测试 `tests/core/test_paged_attention_decode_fastpath.py` 覆盖随机块表、-1 padding、混合/零长度行、
GQA、scrambled 物理块、5-D 旧布局与多 query prefill。

**prefill 也受益**（同一 A/B，三次运行，q_len=seq）：

| batch |  seq | 三次加速范围 |
| ----: | ---: | -----------: |
|     1 |  512 |   1.06–1.09x |
|     1 | 1024 |   1.18–1.19x |
|     8 |  512 |   2.02–2.04x |
|     8 | 1024 |   1.52–1.53x |
|    32 |  512 |   2.13–2.39x |
|    32 | 1024 |   1.59–1.61x |

prefill 的收益小于 decode，因为 attention matmul 本身占比更大；gather 的 Python/同步开销在
长 prompt 上被摊薄。输出与历史内核 max|delta| = 0；`--prefill` 可复现。

**端到端稀释**：在 2 层、hidden=256 的真实 `DecoderModel` + `ContinuousBatchingEngine`
（batch=32，decode 步，含调度/KV 写入/采样）上测同一 A/B，三次运行 **1.41–1.43x**
（13.7 ms vs 19.3–19.5 ms）；batch=8 为 1.13x。kernel 的 6.5x 只有约 1.38x 穿过整步，
因为 engine 的 Python 调度、逐行登记与采样占比很大。脚本：
`scripts/benchmark_paged_engine.py`。

同一轮还把两处 engine 自身开销降下来：采样器的非有限 logits 检查从每行 3 次 host sync
合并为每批一次（`validate=False` 由 engine 在整批预校验后使用），causal mask 从逐行写入
改为一次广播。当前实现（新 kernel + 新采样/掩码 + 批量 pad_sequence）的 decode step 从 **22.2 ms 降到
13.7 ms**；历史 kernel 侧也从 27.9 ms 降到 19.3–19.5 ms。pre-step 的 CPU 构造从 2.5 ms
降到 **0.67 ms**（padded input/position 用 CPU `pad_sequence` 后各一次 H2D，取代每行两次小拷贝）。诚实的结论是
「kernel 6.5x，整步 1.37–1.38x，engine 自身另有约 1.4x」，不是「serving 6.5x」。

**prefill 的最大收益不在 attention，而在 K/V 写入循环**。`PagedKVCache.update` 原本逐
token 做一次 Python 切片写入；2 层、batch=32、prompt=256 的 engine prefill step 实测
**633/616 ms（两次）**，其中绝大部分是每层每行数百次的小写入与调用。改为「每个被触及的
block 写一个连续 slice」后，同一 prefill step 为 **51.5 ms（两次）**，约 **12x**；
对历史 attention kernel 的 A/B 也从 1.01–1.03x 提升到 **1.24–1.27x**。这再次说明
kernel 加速必须经过 engine 级测量：prefill 的真实热点是写入路径，不是 gather。

---

## 4. 为什么是这个量级（结构性解释）

旧实现每个 (token, slot) 对调用一次 `int(top_k_indices[i, k].item())`。CUDA 上 `.item()`
必须等设备把标量拷回主机，于是 8192 tokens × top_k=2 的一层 forward 里发生 **16384 次
device→host 同步**，GPU 在两次同步之间几乎总是空的；同步开销随 token 数线性增长，而真正的
矩阵计算只有毫秒级。

新实现只保留一次主机同步（`bincount(...).tolist()` 读出每个 expert 的 token 数），其余
全部在设备上完成：`topk` → `index_select` 取每个 expert 的 token → expert MLP →
`index_add_` 加权散射。加速比因此随 token 数增长：512 tokens 约 18x，2048 约 53x，
8192 约 99–105x — 这正是「消除 O(T·k) 次同步」的结构决定的形状，而不是测量噪声。

任何时候都能复算这两个数：

```bash
uv run --frozen python scripts/benchmark_moe.py --device cuda --tokens 512 2048 8192 --warmup 2 --reps 5
uv run --frozen python scripts/benchmark_moe.py --device cuda --tokens 4096 --warmup 2 --reps 5 --e2e
```

---

## 5. 适用范围与限制（不要把 100x 说成全局）

- **成立**：`MoE.forward` 训练/推理热路径；单卡 A100、fp32、上述维度与 token 规模。
  8192 tokens 单层训练三次运行 **99–105x**（两次 ≥100x）；2 层 MoE decoder 端到端训练步
  两次运行 **107–110x**。
- **不成立**：整个框架 100x。非 MoE 模块、数据加载、tokenizer、分布式通信、checkpoint IO
  都没有被本改动触及。
- **规模依赖**：MoE 层在 512 tokens 时是 18–20x，不是 100x；token 数越少，同步占比越低。
- **未测**：AMP/bf16、多卡 TP/FSDP、CUDA Graph、真实训练语料上的 epoch 吞吐、CPU 调优
  （torch 线程数固定为默认 128）。这些数字需要单独测量，不能由本报告外推。
- **换入语义**：`reshape` 取代 `view` 后，非连续输入从抛 `RuntimeError` 变为可用；这是
  放宽输入约束，不改变任何原本可运行输入的输出。该行为由
  `tests/core/moe/test_moe_routing_properties.py::test_non_contiguous_input_is_accepted` 锁定。
- **未走捷径**：没有缓存结果、没有跳过某个 expert、没有降低精度；`parity` 列的输出与梯度
  max diff 为 0，端到端 logits max diff 也为 0。

---

## 6. 回归防护

| 防护                                                                            | 位置                                                                                   |
| ------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| 形状/展平等价、非连续输入、token 置换等变、显式加权和参考、全专家梯度、有限输出 | `tests/core/moe/test_moe_routing_properties.py`（6 条 hypothesis 性质测试）            |
| 变异验证：`reshape`→`view` 与删除 routing weight 都会让对应测试变红             | 本报告 §3 同目录测试；命令见该文件的 docstring 与 commit message                       |
| 基准可复现旧/新两侧                                                             | `scripts/benchmark_moe.py`（内嵌历史实现 + `--e2e`）                                   |
| 既有 MoE 测试                                                                   | `tests/core/test_moe.py`、`tests/core/test_moe_integration.py`、`tests/core/moe/` 全绿 |

---

## 6.1 负结果：没有采纳的优化

- **RoPE 的 `position_ids.max().item()` 不是瓶颈**：在 A100 上对单个
  `RotaryPositionEmbedding.forward`（head_dim 16，1 token）做微基准，传 `position_ids`
  比不传多 **约 58 µs/层**（143 → 201 µs，200 次均值）；2 层模型约 0.12 ms，占 13.7 ms
  的 decode step 不到 1%。因此没有为它引入缓存边界/异常回退的复杂度。
- **prefill gather 之后 attention 的 `masked_fill`/线性层已成为主体**：cProfile 显示
  prefill 的线性层与 mask 占比高于 gather；继续改 gather 不会显著改变整步。已实现收益是
  block 写入与输入构造，不再继续微调这部分。
- **不做**：把 prefill 改成稀疏/Flash 内核、或改 kernel 的数值近似；没有实测收益或会改变
  语义，均未纳入。

## 7. 后续可测的下一批热点（未在本轮实施）

`rg -n '\.item\(\)' src/llm` 共 121 处，其中位于每步/每层路径且值得单独测量的有：

- `src/llm/core/paged_attention/attention.py`：按 batch 循环 + 每行 `.item()` 的 K/V gather，
  serving decode 每层都会走；
- `src/llm/core/rope.py` 与 `core/positional_encoding.py`：forward 内的 `.item()`；
- `src/llm/generation/eager.py`：逐 batch 的 Python 循环与 `torch.tensor` 重建；
- `src/llm/serving/batch_engine.py`：逐行 `torch.tensor(...)` 构造输入。

这些是独立优化项，需按本报告同样的 A/B + parity 协议逐个验证，不能合并进本次 100x 结论。
