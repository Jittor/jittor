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

## 参数与示例

[损失函数教程](../tutorials/choosing_a_loss.md)用原生接口比较目标形状、权重和梯度。流式推理可参考[循环网络的状态传递](../tutorials/recurrent_states.md)。

| 用途 | 接口 |
|---|---|
| 网络层与容器 | [`Linear`](reference/linear.md) · [`Conv`](reference/conv.md) · [`Embedding`](reference/embedding.md) · [`Sequential`](reference/sequential.md) |
| 激活与正则化 | [`ReLU`](reference/relu.md) · [`Dropout`](reference/dropout.md) |
| 归一化 | [`BatchNorm`](reference/batch-norm.md) · [`LayerNorm`](reference/layer-norm.md) |
| 循环网络 | [`RNN`](reference/rnn.md) · [`GRU`](reference/gru.md) · [`LSTM`](reference/lstm.md) |
| 单步更新 | [`RNNCell`](reference/rnn-cell.md) · [`GRUCell`](reference/gru-cell.md) · [`LSTMCell`](reference/lstm-cell.md) |
| 单选分类 | [`CrossEntropyLoss`](reference/cross-entropy-loss.md) · [`cross_entropy_loss`](reference/cross-entropy-function.md) · [`nll_loss`](reference/nll-loss.md) |
| 二分类与多标签 | [`BCEWithLogitsLoss`](reference/bce-with-logits.md) · [`BCELoss`](reference/bce.md) |
| 回归损失 | [`MSELoss`](reference/mse-loss.md) · [`L1Loss`](reference/l1.md) · [`smooth_l1_loss`](reference/smooth-l1-loss.md) |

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
reference/rnn
reference/gru
reference/lstm
reference/rnn-cell
reference/gru-cell
reference/lstm-cell
reference/cross-entropy-loss
reference/cross-entropy-function
reference/nll-loss
reference/bce-with-logits
reference/bce
reference/mse-loss
reference/l1
reference/smooth-l1-loss
```
-->

查询、键和值的形状，掩码的用法和变长序列的处理见[注意力接口](nn-attention.md)。

:::{autopublicmodule} jittor.nn
:::

## jittor.Module

用[推理快照教程](../tutorials/inference_snapshot.md)检查哪些张量会写入文件，以及如何在加载后核对预测。

| 用途 | 接口 |
|---|---|
| 找到子模块 | [`modules`](reference/module-modules.md) · [`named_modules`](reference/module-named-modules.md) |
| 选择需要优化的参数 | [`parameters`](reference/module-parameters.md) · [`named_parameters`](reference/module-named-parameters.md) |
| 记录运行统计量 | [`register_buffer`](reference/module-register-buffer.md) · [`named_buffers`](reference/module-named-buffers.md) |
| 切换训练与评估模式 | [`train`](reference/module-train.md) · [`eval`](reference/module-eval.md) |
| 导出和恢复状态 | [`state_dict`](reference/module-state-dict.md) · [`load_state_dict`](reference/module-load-state-dict.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/module-modules
reference/module-named-modules
reference/module-parameters
reference/module-named-parameters
reference/module-register-buffer
reference/module-named-buffers
reference/module-train
reference/module-eval
reference/module-state-dict
reference/module-load-state-dict
```
-->

:::{apilist} jittor.Module
:::
