# jittor.Var

[返回目录](index.md) · [English](var.en.md)

对单个张量调用的方法。区别形状变化、数据复制和读取标量。

| 需要的结果 | 调用 | 返回值和限制 |
| --- | --- | --- |
| 一个数，例如平均损失 | `x.item()` | 返回 Python 标量。张量必须恰好含一个元素，形状可以是 `(1, 1)`。 |
| 整批预测值 | `x.numpy()` | 返回主机上的 NumPy 数组，保留张量形状。GPU 上的结果需要传到主机。 |
| 继续用张量计算 | `x.sync()` | 执行得到 `x` 所需的计算并返回张量，无需转成 NumPy 数组。 |

读取数值可能需要等待设备。训练时只在记录指标时读取损失。[调试示例](../guides/debugging.md)用 `numpy()` 检查所有元素，再用 `item()` 读取求和结果。

## 参数与示例

| 用途 | 接口 |
|---|---|
| 执行并读取结果 | [`sync`](reference/var-sync.md) · [`item`](reference/var-item.md) · [`numpy`](reference/var-numpy.md) |
| 改变形状 | [`reshape`](reference/var-reshape.md) · [`view`](reference/var-view.md) · [`flatten`](reference/var-flatten.md) |
| 调整轴的顺序 | [`transpose`](reference/var-transpose.md) · [`permute`](reference/var-permute.md) |
| 增删长度为 1 的轴 | [`unsqueeze`](reference/var-unsqueeze.md) · [`squeeze`](reference/var-squeeze.md) |
| 整理存储布局 | [`contiguous`](reference/var-contiguous.md) |
| 管理梯度 | [`detach`](reference/var-detach.md) · [`stop_grad`](reference/var-stop-grad.md) · [`start_grad`](reference/var-start-grad.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/var-sync
reference/var-item
reference/var-numpy
reference/var-reshape
reference/var-view
reference/var-flatten
reference/var-transpose
reference/var-permute
reference/var-unsqueeze
reference/var-squeeze
reference/var-contiguous
reference/var-detach
reference/var-stop-grad
reference/var-start-grad
```
-->

:::{apilist} jittor.Var
:::
