# jittor.nn.functional

[返回目录](index.md) · [English](functional.en.md)

以函数形式调用神经网络运算。

用 `jittor.nn.functional` 中的函数直接计算。`linear` 接收调用方传入的权重和偏置。需要模型保存并更新这两个张量时，通常把 [Linear](reference/linear.md) 层登记为子模块。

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

查询、键和值的形状，掩码的用法和变长序列的处理见[注意力接口](nn-attention.md)。

:::{apilist} jittor.nn.functional
:::
