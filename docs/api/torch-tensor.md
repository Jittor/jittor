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

详细说明：[torch.Tensor.backward](reference/torch-backward.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-backward
```
-->

:::{apilist} torch.Tensor
:::
