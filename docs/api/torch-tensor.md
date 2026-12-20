# torch.Tensor

[返回目录](index.md) · [English](torch-tensor.en.md)

兼容张量的方法和存储接口。

以下列出 Jittor 的 [Torch 兼容层](../compatibility/torch.md) 提供的入口。整体为部分支持，参数、设备和执行方式可能与 PyTorch 不同。

| 方法 | 参数与返回值 |
| --- | --- |
| `x.to(device=device, dtype=dtype)` | 返回位于目标设备、具有指定类型的张量。请接收返回值。无需转换时可能返回原对象。 |
| `x.detach()` | 返回不跟踪梯度的张量，适合在计算统计量前断开求导关系。 |
| `x.item()` | 将仅含一个元素的张量读成 Python 标量。读取设备上的结果可能需要等待计算完成。 |

原生 `jt.grad(loss, x)` 直接返回梯度。兼容接口的 `loss.backward()` 返回 `None`，梯度累加到参与计算且需要求导的叶张量的 `.grad` 中。对多元素输出调用 `backward` 时，用 `gradient` 传入与输出同形状的上游梯度。

## 参数与示例

交换轴时用 `transpose` 或 `permute`。想在保留元素逻辑顺序的同时拆分或合并维度，可以用 `reshape`。必须与原张量共享存储时，用 `view` 检查能否直接按目标形状查看。

通过[拆分和合并注意力头](../tutorials/torch_tensor_layout.md)，逐项检查为什么形状相同的张量可能在同一位置有不同的值。

通过[多分支模型的梯度和快照](../tutorials/gradient_branches.md)检查梯度是否传回共享特征。

| 用途 | 接口 |
|---|---|
| 改变形状 | [`reshape`](reference/torch-tensor-reshape.md) · [`view`](reference/torch-tensor-view.md) · [`flatten`](reference/torch-tensor-flatten.md) |
| 改变轴顺序 | [`transpose`](reference/torch-tensor-transpose.md) · [`permute`](reference/torch-tensor-permute.md) |
| 增删长度为 1 的轴 | [`unsqueeze`](reference/torch-tensor-unsqueeze.md) · [`squeeze`](reference/torch-tensor-squeeze.md) |
| 整理连续存储 | [`contiguous`](reference/torch-tensor-contiguous.md) |
| 启动反向传播 | [`backward`](reference/torch-backward.md) |
| 读取到 Python 或 NumPy | [`item`](reference/torch-tensor-item.md) · [`numpy`](reference/torch-tensor-numpy.md) |
| 复制或切换设备与类型 | [`to`](reference/torch-tensor-to.md) · [`cpu`](reference/torch-tensor-cpu.md) · [`clone`](reference/torch-tensor-clone.md) |
| 控制梯度 | [`detach`](reference/torch-tensor-detach.md) · [`requires_grad_`](reference/torch-tensor-requires-grad.md) · [`retain_grad`](reference/torch-tensor-retain-grad.md) |
| 求和、连乘与均值 | [`sum`](reference/torch-tensor-sum.md) · [`mean`](reference/torch-tensor-mean.md) |
| 最值及其位置 | [`min`](reference/torch-tensor-min.md) · [`max`](reference/torch-tensor-max.md) · [`argmin`](reference/torch-tensor-argmin.md) · [`argmax`](reference/torch-tensor-argmax.md) |
| 跨多个轴比较 | [`amin`](reference/torch-tensor-amin.md) · [`amax`](reference/torch-tensor-amax.md) · [`aminmax`](reference/torch-tensor-aminmax.md) |
| 方差与标准差 | [`var`](reference/torch-tensor-var.md) · [`std`](reference/torch-tensor-std.md) |
| 检查条件与计数 | [`all`](reference/torch-tensor-all.md) · [`any`](reference/torch-tensor-any.md) · [`count_nonzero`](reference/torch-tensor-count-nonzero.md) |
| 稳定计算指数之和的对数 | [`logsumexp`](reference/torch-tensor-logsumexp.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-tensor-reshape
reference/torch-tensor-view
reference/torch-tensor-flatten
reference/torch-tensor-transpose
reference/torch-tensor-permute
reference/torch-tensor-unsqueeze
reference/torch-tensor-squeeze
reference/torch-tensor-contiguous
reference/torch-backward
reference/torch-tensor-item
reference/torch-tensor-numpy
reference/torch-tensor-to
reference/torch-tensor-cpu
reference/torch-tensor-clone
reference/torch-tensor-detach
reference/torch-tensor-requires-grad
reference/torch-tensor-retain-grad
reference/torch-tensor-sum
reference/torch-tensor-mean
reference/torch-tensor-min
reference/torch-tensor-max
reference/torch-tensor-argmin
reference/torch-tensor-argmax
reference/torch-tensor-amin
reference/torch-tensor-amax
reference/torch-tensor-aminmax
reference/torch-tensor-var
reference/torch-tensor-std
reference/torch-tensor-all
reference/torch-tensor-any
reference/torch-tensor-count-nonzero
reference/torch-tensor-logsumexp
```
-->

:::{apilist} torch.Tensor
:::
