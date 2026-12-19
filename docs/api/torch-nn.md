# torch.nn

[返回目录](index.md) · [English](torch-nn.en.md)

网络层、模型参数和钩子。

以下列出 Jittor 的 [Torch 兼容层](../compatibility/torch.md) 提供的入口。整体为部分支持，参数、设备和执行方式可能与 PyTorch 不同。

| 接口 | 参数与返回值 |
| --- | --- |
| `Linear(in_features, out_features, bias=True)` | 返回线性层。调用该层时，输入的最后一维必须为 `in_features`，输出将这一维替换成 `out_features`，其余维度不变。设 `bias=False` 可省去偏置。 |
| `model.parameters(recurse=True)` | 返回可迭代的参数集合，默认包含子模块参数，可传给[优化器](torch-optim.md)。 |
| `model.eval()` | 返回模型本身，并把子模块切到评估模式。它不会关闭求导，推理时可配合 `torch.no_grad()`。 |

自定义原生 Jittor 模块通常实现 `execute`，继承 `torch.nn.Module` 时实现 `forward`。两者都通过 `model(x)` 调用，让已注册的钩子生效。

## 参数与示例

[损失函数教程](../tutorials/choosing_a_loss.md)用原生接口比较目标形状、权重和梯度。

| 用途 | 接口 |
|---|---|
| 线性层 | [`Linear`](reference/torch-linear.md) |
| 分类损失 | [`CrossEntropyLoss`](reference/torch-cross-entropy-loss.md) · [`NLLLoss`](reference/torch-nll-loss.md) · [`BCEWithLogitsLoss`](reference/torch-bce-with-logits-loss.md) |
| 回归损失 | [`L1Loss`](reference/torch-l1-loss.md) · [`MSELoss`](reference/torch-mse-loss.md) · [`SmoothL1Loss`](reference/torch-smooth-l1-loss.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-linear
reference/torch-cross-entropy-loss
reference/torch-nll-loss
reference/torch-bce-with-logits-loss
reference/torch-l1-loss
reference/torch-mse-loss
reference/torch-smooth-l1-loss
```
-->

:::{apilist} torch.nn
:::

## torch.nn.Module

:::{apilist} torch.nn.Module
:::
