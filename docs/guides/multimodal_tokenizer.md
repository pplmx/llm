# 多模态 tokenizer：离散图像词表

`multimodal/tokenizer.py` 补上 12.3 缺的最后一块：把**连续的**图像 token 变成
**离散的**词表 id。

`multimodal/preprocess.py` 的 `ImagePatchPreprocessor` 输出 `[B, N, embed_dim]`
的连续向量——模型能用，但它不是一个 vocabulary：没有有限的 token 集合，也没有
整数 id，因而无法和文本共享同一个 id 空间。离散化就是这一步。

## 它是什么，不是什么

**是** tokenizer：定义一个有限集合（`codebook_size` 个图像 token）、给每个一个
整数 id、并能把 id 变回模型消费的 embedding。id 可以整体偏移到文本词表之后，和
文本共用一套 id（`to_vocabulary_ids`）。

**不是**训练好的 VQ-VAE：这里没有 encoder/decoder 网络，也没有重建损失。码本通过
k-means 初始化（或带种子的正态分布），之后可以用 `update_codebook` 更新。完整的
VQ-VAE 训练是多模态预训练的后续工作（对应 12.1 里尚未完成的数据管线那条）。

## 基本用法

```python
import torch

from llm.multimodal import DiscreteImageTokenizer
from llm.multimodal.preprocess import ImagePatchPreprocessor

image = torch.randn(2, 3, 32, 32)
preprocess = ImagePatchPreprocessor(in_channels=3, patch_size=8, embed_dim=16, image_h=32, image_w=32)
tokens = preprocess(image)  # [B, 16, 16] 连续图像 token

tokenizer = DiscreteImageTokenizer(codebook_size=512, embed_dim=16, vocabulary_offset=32000)
quantized, ids = tokenizer(tokens)  # ids: [B, 16]，取值 0..511
vocab_ids = tokenizer.to_vocabulary_ids(ids)  # 32000..32511，和文本共用一套 id
back = tokenizer.decode(ids)  # [B, 16, 16] embedding
```

## 三个设计决定

### 距离在 float64 里算

平方 L2 距离是 `embed_dim` 个平方项的和。在 `embed_dim=768` 时，float16（上限
65504）会直接上溢——每个码的距离都变成 `inf`，`argmin` 于是**恒定返回 0**，
和数据无关。这种失效不会报错，只会让整个词表退化成单个 token。所以搜索在
float64 中进行，返回的 index 再转回原 dtype。

测试 `test_the_search_survives_a_dtype_whose_squares_would_overflow` 用 float16
的 768 维数据，与 float64 暴力参考逐位对比——同 dtype 的自洽检查看不到这个问题。

### 码本用 k-means 初始化

随机初始化的码本在成簇数据上会留下**死码**：某个码从未被选中，就停在随机初值，
占着词表位置却什么也不做。`initialize_with_kmeans` 用 k-means++ 播种再跑 Lloyd
迭代，实测在成簇数据上 8 个码全部可达（`usage_fraction == 1.0`）。

### 坍缩指标有明确边界

`update_codebook` 返回三个数：

| 指标                 | 含义                       | 边界                                  |
| -------------------- | -------------------------- | ------------------------------------- |
| `quantization_error` | token 到其码的平均平方距离 | token 落在码上时为 0                  |
| `usage_fraction`     | 本批用到的码比例           | 全部用上为 1.0                        |
| `perplexity`         | 使用分布的 `exp(熵)`       | 均匀用 `K` 个码为 `K`，只用一个码为 1 |

`perplexity` 是 VQ-VAE 里判断码本坍缩的标准量：它把"用了多少码"折算成一个
等效码数。写成原始熵（忘记 `exp`）会让均匀使用时报告 `ln(4)≈1.39` 而不是 4——
测试在两端都钉了边界。

## straight-through

`forward` 默认用 VQ-VAE 的 straight-through 估计器：前向值来自码本，梯度直接穿到
encoder 输出。所以 `d(sum(quantized))/d(tokens) == 1`——普通反向会得到 0，因为
`argmin` 本身不可导。

需要硬量化（例如评估码本覆盖率）时传 `straight_through=False`。

## 与文本词表共用 id 空间

```python
tokenizer = DiscreteImageTokenizer(codebook_size=512, embed_dim=16, vocabulary_offset=32000)
ids = tokenizer.encode(tokens)  # 0..511
shared = tokenizer.to_vocabulary_ids(ids)  # 32000..32511
restored = tokenizer.from_vocabulary_ids(shared)
```

越界的 id 两个方向都会拒绝：`decode` 要求 `[0, codebook_size)`，
`from_vocabulary_ids` 要求 `[offset, offset + codebook_size)`。

## 验证口径

`tests/multimodal/test_tokenizer.py` 的 22 个测试对照独立参考，而不是自洽：

- 最近邻分配与**暴力逐码求差**逐位一致；
- `float16` 大维度下的结果与 `float64` 参考一致；
- 量化自身输出是幂等的（不会漂到别的码）；
- k-means 初始化在成簇数据上覆盖整个词表，同种子可复现，点数少于码数时不崩；
- `perplexity` / `usage_fraction` 在均匀与坍缩两端都命中理论值；
- straight-through 的梯度是 1，关闭后为 0；
- 码本是 `nn.Parameter`，因此随 tokenizer 一起保存/加载。
