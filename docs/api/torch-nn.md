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

## 网络层和容器

| 用途 | 接口 |
|---|---|
| 卷积与嵌入 | [`Conv2d`](reference/torch-conv2d.md) · [`Embedding`](reference/torch-embedding.md) |
| 归一化与正则化 | [`BatchNorm2d`](reference/torch-batch-norm2d.md) · [`LayerNorm`](reference/torch-layer-norm.md) · [`Dropout`](reference/torch-dropout.md) |
| 组合子模块 | [`Sequential`](reference/torch-sequential.md) · [`ModuleList`](reference/torch-module-list.md) · [`ModuleDict`](reference/torch-module-dict.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-conv2d
reference/torch-embedding
reference/torch-batch-norm2d
reference/torch-layer-norm
reference/torch-dropout
reference/torch-sequential
reference/torch-module-list
reference/torch-module-dict
```
-->

## 注意力与填充

[多头注意力模块](reference/torch-mha.md)管理投影参数并能返回每个头的权重。已有投影结果时，可用[缩放点积注意力函数](reference/torch-sdpa.md)。两个接口的布尔掩码含义相反，参见[变长批次的数值对照](../tutorials/attention_padding.md)。

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-mha
```
-->

:::{apilist} torch.nn
:::

## torch.nn.Module

[共享特征模型](../tutorials/shared_heads.md)演示如何登记两个独立的预测头并核对共享权重的梯度。

| 用途 | 接口 |
|---|---|
| 找到子模块 | [`modules`](reference/torch-module-modules.md) · [`named_modules`](reference/torch-module-named-modules.md) |
| 选择需要优化的参数 | [`parameters`](reference/torch-module-parameters.md) · [`named_parameters`](reference/torch-module-named-parameters.md) |
| 记录运行统计量 | [`register_buffer`](reference/torch-module-register-buffer.md) · [`named_buffers`](reference/torch-module-named-buffers.md) |
| 切换训练与评估模式 | [`train`](reference/torch-module-train.md) · [`eval`](reference/torch-module-eval.md) |
| 导出和恢复状态 | [`state_dict`](reference/torch-module-state-dict.md) · [`load_state_dict`](reference/torch-module-load-state-dict.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-module-modules
reference/torch-module-named-modules
reference/torch-module-parameters
reference/torch-module-named-parameters
reference/torch-module-register-buffer
reference/torch-module-named-buffers
reference/torch-module-train
reference/torch-module-eval
reference/torch-module-state-dict
reference/torch-module-load-state-dict
```
-->

:::{apilist} torch.nn.Module
:::
