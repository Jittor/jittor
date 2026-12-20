# torch

[返回目录](index.md) · [English](torch.en.md)

兼容层的张量构造、运算和诊断。

以下列出 Jittor 的 [Torch 兼容层](../compatibility/torch.md) 提供的入口。整体为部分支持，参数、设备和执行方式可能与 PyTorch 不同。

| 创建张量 | 参数与返回值 |
| --- | --- |
| `torch.tensor(data, dtype=None, device=None)` | 从数值或嵌套序列创建张量。传入已有张量时会复制数据并断开原有的求导关系。 |
| `torch.as_tensor(data)` | 输入已是兼容张量，且无需转换类型或设备时，可直接返回原张量。需要独立修改数据时请先复制。 |

原生代码常用 `jt.array` 创建 `jt.Var`。兼容接口中，`torch.tensor` 默认不跟踪梯度。要对浮点输入本身求导，创建时指定 `requires_grad=True`。仅训练模型参数时，输入无需开启求导。

## 参数与示例

给定步长时用 `arange`，序列不包含终点。需要按指定点数从起点排到终点时用 `linspace`。

用[混淆矩阵和 F1](../tutorials/classification_metrics.md)检查分类预测，了解为什么直接平均每批的准确率会产生偏差。

[分块向量检索](../tutorials/vector_search.md)用原生接口把矩阵乘法、前 k 项选择和索引取值串在一起。

| 用途 | 接口 |
|---|---|
| 从数据创建张量 | [`tensor`](reference/torch-tensor.md) |
| 按形状填充值 | [`ones`](reference/torch-ones.md) · [`full`](reference/torch-full.md) |
| 沿用已有张量形状 | [`zeros_like`](reference/torch-zeros-like.md) · [`ones_like`](reference/torch-ones-like.md) · [`full_like`](reference/torch-full-like.md) · [`empty_like`](reference/torch-empty-like.md) |
| 指定步长或点数 | [`arange`](reference/torch-arange.md) · [`linspace`](reference/torch-linspace.md) |
| 控制梯度记录 | [`no_grad`](reference/torch-no-grad.md) · [`enable_grad`](reference/torch-enable-grad.md) · [`inference_mode`](reference/torch-inference-mode.md) |
| 求和与平均 | [`sum`](reference/torch-sum.md) · [`mean`](reference/torch-mean.md) |
| 查找极值 | [`min`](reference/torch-min.md) · [`max`](reference/torch-max.md) |
| 查找极值所在位置 | [`argmin`](reference/torch-argmin.md) · [`argmax`](reference/torch-argmax.md) |
| 检查布尔条件 | [`all`](reference/torch-all.md) · [`any`](reference/torch-any.md) |
| 矩阵乘法和张量收缩 | [`matmul`](reference/torch-matmul.md) · [`bmm`](reference/torch-bmm.md) · [`einsum`](reference/torch-einsum.md) |
| 合并输入 | [`cat`](reference/torch-cat.md) · [`stack`](reference/torch-stack.md) |
| 沿某个轴拆分 | [`split`](reference/torch-split.md) · [`chunk`](reference/torch-chunk.md) |
| 复制或扩展某个轴 | [`repeat_interleave`](reference/torch-repeat-interleave.md) |
| 取出最高或最低的几个分数 | [`topk`](reference/torch-topk.md) |
| 按索引选取元素或整行 | [`index_select`](reference/torch-index-select.md) · [`gather`](reference/torch-gather.md) · [`take_along_dim`](reference/torch-take-along-dim.md) |
| 按条件选取或替换 | [`where`](reference/torch-where.md) · [`masked_fill`](reference/torch-masked-fill.md) |
| 求和、连乘与均值 | [`nanmean`](reference/torch-nanmean.md) |
| 跨多个轴比较 | [`amin`](reference/torch-amin.md) · [`amax`](reference/torch-amax.md) · [`aminmax`](reference/torch-aminmax.md) |
| 方差与标准差 | [`var`](reference/torch-var.md) · [`std`](reference/torch-std.md) · [`var_mean`](reference/torch-var-mean.md) · [`std_mean`](reference/torch-std-mean.md) |
| 检查条件与计数 | [`count_nonzero`](reference/torch-count-nonzero.md) |
| 稳定计算指数之和的对数 | [`logsumexp`](reference/torch-logsumexp.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-tensor
reference/torch-ones
reference/torch-full
reference/torch-zeros-like
reference/torch-ones-like
reference/torch-full-like
reference/torch-empty-like
reference/torch-arange
reference/torch-linspace
reference/torch-no-grad
reference/torch-enable-grad
reference/torch-inference-mode
reference/torch-sum
reference/torch-mean
reference/torch-min
reference/torch-max
reference/torch-argmin
reference/torch-argmax
reference/torch-all
reference/torch-any
reference/torch-matmul
reference/torch-bmm
reference/torch-einsum
reference/torch-cat
reference/torch-stack
reference/torch-split
reference/torch-chunk
reference/torch-repeat-interleave
reference/torch-topk
reference/torch-index-select
reference/torch-gather
reference/torch-take-along-dim
reference/torch-where
reference/torch-masked-fill
reference/torch-nanmean
reference/torch-amin
reference/torch-amax
reference/torch-aminmax
reference/torch-var
reference/torch-std
reference/torch-var-mean
reference/torch-std-mean
reference/torch-count-nonzero
reference/torch-logsumexp
```
-->

:::{apilist} torch
:::
