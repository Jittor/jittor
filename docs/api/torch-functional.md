# torch.nn.functional

[返回目录](index.md) · [English](torch-functional.en.md)

函数式网络运算、初始化和权重工具。

以下列出 Jittor 的 [Torch 兼容层](../compatibility/torch.md) 提供的入口。整体为部分支持，参数、设备和执行方式可能与 PyTorch 不同。

激活兼容层后，可以用 `torch.nn.functional` 在 `forward` 中组合张量运算。例如[两个预测头](../tutorials/shared_heads.md)共用的投影权重保存在 [Linear](reference/torch-linear.md) 里，随后用 `glu` 切分特征并计算门值。

## 按输入和输出选择函数

| 目标 | 函数 | 需要确认的细节 |
|---|---|---|
| 保留正数、压低负数 | `relu`、`leaky_relu`、`prelu` | 固定负斜率用 `leaky_relu`。要学习每个通道的斜率，将参数传给 `prelu`。 |
| 为多个独立标签估计概率 | `sigmoid`、`log_sigmoid` | 每个标签独立计算。如果损失直接接收 logits，训练前向无需先转成概率。 |
| 把一组类别分数归一化 | `softmax`、`log_softmax` | 形状为 `(N, T, C)` 且类别在末轴时显式传 `dim=-1`。 |
| 按相似度匹配向量 | `normalize`、`cosine_similarity` | 归一化保留向量轴，计算相似度后该轴消失。 |
| 从特征生成门值 | `glu` | 拆分轴长度必须为偶数，输出宽度减半。 |
| 逐项核对回归误差 | `l1_loss`、`mse_loss`、`huber_loss` | 先用 `reduction='none'` 查看各位置的损失，再决定怎样求平均。 |

注意 `dropout` 的默认行为。原生接口默认 `is_train=False`，Torch 兼容函数默认 `training=True`。如果在模型里直接调用函数，可传入 `training=self.training`，让它跟随模型切换。各函数下方的“参数、返回值与 CPU 示例”可展开查看具体输入、输出和代码。

## 注意力与填充

[多头注意力模块](reference/torch-mha.md)管理投影参数并能返回每个头的权重。已有投影结果时，可用[缩放点积注意力函数](reference/torch-sdpa.md)。两个接口的布尔掩码含义相反，参见[变长批次的数值对照](../tutorials/attention_padding.md)。

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-sdpa
```
-->

:::{apilist} torch.nn.functional
:::

## torch.nn.init

:::{apilist} torch.nn.init
:::

## torch.nn.utils

:::{apilist} torch.nn.utils
:::
