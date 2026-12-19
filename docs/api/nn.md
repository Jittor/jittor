# jittor.nn

[返回目录](index.md) · [English](nn.en.md)

构造网络层与管理模型状态。

| 接口 | 参数和返回值 | 常见区别 |
| --- | --- | --- |
| `nn.Module` | 子类在 `execute` 中接收输入、返回计算结果。调用实例 `model(x)` 得到这个结果。 | 调用实例会运行已注册的前向钩子。Torch 兼容模式的子类使用 `forward`。 |
| `nn.Linear(in_features, out_features, bias=True)` | 返回一个线性层。输入最后一维须为 `in_features`，输出将该维变为 `out_features`。 | 权重形状为 `(out_features, in_features)`。设 `bias=False` 可省去偏置。 |
| `model.parameters()` | 默认递归返回模型及子模块的参数列表，可交给优化器。 | 需要同时查看参数名时用 `named_parameters()`。 |
| `model.eval()` 和 `model.train()` | 切换模型和子模块的推理或训练行为，返回模型本身。 | `eval()` 影响 Dropout 和批归一化。推理时若要关闭求导，另用 `jt.no_grad()`。 |

[快速开始](../getting-started/quickstart.md)把四个单特征样本送入 `nn.Linear(1, 1)`，输入与输出形状都是 `(4, 1)`。

详细说明：[jittor.nn.Linear](reference/linear.md) · [jittor.nn.Conv](reference/conv.md) · [jittor.nn.Embedding](reference/embedding.md) · [jittor.nn.Sequential](reference/sequential.md) · [jittor.nn.ReLU](reference/relu.md) · [jittor.nn.Dropout](reference/dropout.md) · [jittor.nn.BatchNorm](reference/batch-norm.md) · [jittor.nn.LayerNorm](reference/layer-norm.md) · [jittor.nn.CrossEntropyLoss](reference/cross-entropy-loss.md) · [jittor.nn.MSELoss](reference/mse-loss.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/linear
reference/conv
reference/embedding
reference/sequential
reference/relu
reference/dropout
reference/batch-norm
reference/layer-norm
reference/cross-entropy-loss
reference/mse-loss
```
-->

:::{autopublicmodule} jittor.nn
:::

## jittor.Module

:::{apilist} jittor.Module
:::
