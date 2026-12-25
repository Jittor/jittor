# core.api

[返回目录](index.md) · [English](core.en.md)

创建张量、求导、保存和加载。通常用 jt 作为 jittor 的别名。

这里列出 `jittor` 下可直接调用的对象。另见[张量方法](var.md)和[底层算子](ops.md)。

| 调用 | 参数 | 返回值和用法 |
| --- | --- | --- |
| `jt.array(data, dtype=None)` | `data` 可以是数值、列表、NumPy 数组或已有张量。省略 `dtype` 时自动推断类型。 | 返回一个 `Var`。输入是整数但需要求导时，先指定浮点类型，如 `float32`。 |
| `jt.reshape(x, *shape)` | 目标形状可传元组或多个维度，元素总数必须不变。一个维度可以用 `-1` 自动推断。 | 返回指定形状的张量，元素顺序不变。非连续输入可能需要复制。 |
| `jt.grad(loss, targets, retain_graph=True)` | `loss` 是要求导的输出，`targets` 是一个张量或张量列表。需要再次对同一张图求导时保留计算图。 | 单个目标返回一个梯度张量，列表返回对应顺序的梯度列表。求导不会更新参数。 |

[自动微分示例](../notes/index.md)展示了如何从三个输入值算出损失和梯度。需要更新参数时，参见[优化器](optim.md)。

## 参数与示例

给定步长时用 `arange`，序列不包含终点。需要按指定点数从起点排到终点时用 `linspace`。

矩阵运算可以从[拟合直线](../tutorials/least_squares.md)入手。想了解信号处理，可以试试[频谱分析与滤波](../tutorials/spectral_filtering.md)。

[分块向量检索](../tutorials/vector_search.md)用原生接口把矩阵乘法、前 k 项选择和索引取值串在一起。

| 用途 | 接口 |
|---|---|
| 从数据创建张量 | [`array`](reference/array.md) |
| 按形状填充值 | [`zeros`](reference/zeros.md) · [`ones`](reference/ones.md) · [`full`](reference/full.md) |
| 沿用已有张量形状 | [`zeros_like`](reference/zeros-like.md) · [`ones_like`](reference/ones-like.md) · [`full_like`](reference/full-like.md) |
| 指定步长或点数 | [`arange`](reference/arange.md) · [`linspace`](reference/linspace.md) |
| 调整形状和轴顺序 | [`reshape`](reference/reshape.md) · [`transpose`](reference/transpose.md) |
| 合并多个张量 | [`stack`](reference/stack.md) · [`concat`](reference/concat.md) |
| 查找最大值的位置 | [`argmax`](reference/argmax.md) |
| 计算和控制梯度 | [`grad`](reference/grad.md) · [`no_grad`](reference/no-grad.md) · [`enable_grad`](reference/enable-grad.md) |
| 定义模型 | [`Module`](reference/module.md) |
| 矩阵乘法和张量收缩 | [`matmul`](reference/matmul.md) · [`bmm`](reference/bmm.md) · [`einsum`](reference/einsum.md) |
| 沿某个轴拆分 | [`split`](reference/split.md) · [`chunk`](reference/chunk.md) |
| 复制或扩展某个轴 | [`expand`](reference/expand.md) · [`repeat`](reference/repeat.md) · [`repeat_interleave`](reference/repeat-interleave.md) |
| 取出最高或最低的几个分数 | [`topk`](reference/topk.md) |
| 按索引选取元素或整行 | [`index_select`](reference/index-select.md) · [`gather`](reference/gather.md) |
| 按条件选取或替换 | [`where`](reference/where.md) · [`masked_fill`](reference/masked-fill.md) |
| 求和、连乘与均值 | [`sum`](reference/sum.md) · [`prod`](reference/prod.md) · [`mean`](reference/mean.md) |
| 最值及其位置 | [`min`](reference/min.md) · [`max`](reference/max.md) · [`argmin`](reference/argmin.md) |
| 跨多个轴比较 | [`amin`](reference/amin.md) · [`amax`](reference/amax.md) |
| 方差与标准差 | [`var`](reference/var.md) · [`std`](reference/std.md) |
| 检查条件与计数 | [`all`](reference/all.md) · [`any`](reference/any.md) · [`count_nonzero`](reference/count-nonzero.md) |
| 稳定计算指数之和的对数 | [`logsumexp`](reference/logsumexp.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/array
reference/zeros
reference/ones
reference/full
reference/zeros-like
reference/ones-like
reference/full-like
reference/arange
reference/linspace
reference/reshape
reference/transpose
reference/stack
reference/concat
reference/argmax
reference/grad
reference/no-grad
reference/enable-grad
reference/module
reference/matmul
reference/bmm
reference/einsum
reference/split
reference/chunk
reference/expand
reference/repeat
reference/repeat-interleave
reference/topk
reference/index-select
reference/gather
reference/where
reference/masked-fill
reference/sum
reference/prod
reference/mean
reference/min
reference/max
reference/argmin
reference/amin
reference/amax
reference/var
reference/std
reference/all
reference/any
reference/count-nonzero
reference/logsumexp
```
-->

原生 `jt.Var` 支持 `weakref.ref` 和 `weakref.finalize`。弱引用跟踪 Python 包装对象的生命周期。
同一底层存储的其他视图可以继续存活。定义带 `__slots__` 的子类时，继承基类的弱引用槽即可。
如果子类此前显式声明了 `"__weakref__"`，升级后请从 `__slots__` 中移除这一项。

:::{autopublicmodule} jittor
:::
