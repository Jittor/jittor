# jittor.nn.LSTM

`class jittor.nn.LSTM(input_size, hidden_size, num_layers=1, bias=True, batch_first=False, dropout=0, bidirectional=False, proj_size=0)`

<!-- implementation -->

逐步更新隐藏状态 h 和记忆状态 c。隐藏状态既供下一步使用，也作为本层的输出。记忆状态在同一层内部传递。需要在每一步读取或改写记忆时，可以使用 [LSTMCell](lstm-cell.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input_size` | int | 必填 | 每个时间步的输入特征数 I，等于输入的最后一维。 |
| `hidden_size` | int | 必填 | 记忆状态的宽度 H，每组门也有 H 个分量。 |
| `num_layers` | int | `1` | 循环层数 L。上层逐步读取前一层的输出序列。 |
| `bias` | bool | `True` | 为输入和上一隐藏状态的线性变换分别添加偏置。 |
| `batch_first` | bool | `False` | 设为 `True` 时，三维输入和输出序列以批量轴开头。状态轴顺序保持不变。 |
| `dropout` | float | `0` | 训练时相邻循环层之间的丢弃概率。单层时没有层间丢弃。 |
| `bidirectional` | bool | `False` | 增加独立的反向递推，将两个方向的结果沿特征轴拼接。 |
| `proj_size` | int | `0` | 正值将输出和隐藏状态投影到指定宽度，0 表示关闭投影。 |

## 调用与返回

`output, (hn, cn) = layer(x, (h0, c0))`。将两个初始状态打包为一个元组，顺序是隐藏状态在前、记忆状态在后。只传 `x` 时两者都从零开始。建议输入和状态使用 FP32 的 `jt.Var`。

T 表示时间步数，B 表示批量大小，D 为方向数，单向取 1，双向取 2。P 为每个方向的输出宽度，启用投影时等于 `proj_size`，否则等于 H。

| 张量 | 默认 | `batch_first=True` | 无批量轴 |
|---|---|---|---|
| 输入 x | `(T, B, I)` | `(B, T, I)` | `(T, I)` |
| 顶层序列 output | `(T, B, D*P)` | `(B, T, D*P)` | `(T, D*P)` |
| 隐藏状态 h0、hn | `(L*D, B, P)` | `(L*D, B, P)` | `(L*D, P)` |
| 记忆状态 c0、cn | `(L*D, B, H)` | `(L*D, B, H)` | `(L*D, H)` |

双向时，两个状态张量都按层排序，第 k 层从 0 编号，正向和反向的索引依次为 `2*k`、`2*k+1`。每步输出先放正向再放反向。若用两个方向的终态分类，可将 `hn[-2]` 和 `hn[-1]` 沿特征轴拼接，分类层需要 `2*P` 个输入特征。

## 可学习参数

`weight_ih_l0` 为 `(4*H, I)`，更高层的输入宽度为 `D*P`。各层的循环权重如 `weight_hh_l0` 为 `(4*H, P)`。两组可选偏置各长 `4*H`。四段依次对应输入门、遗忘门、候选记忆和输出门。启用投影时，`weight_hr_l0` 为 `(P, H)`，只投影隐藏状态。反向参数名追加 `_reverse`。

## 示例

记忆宽度为 2，投影只保留第一个分量。门的权重都为零且没有偏置，遗忘门和输出门均为 0.5，候选记忆为零。记忆每步减半，隐藏状态等于第一个记忆分量取双曲正切后的一半。

```python
import jittor as jt
import numpy as np
from jittor import nn

jt.flags.use_cuda = 0
layer = nn.LSTM(1, 2, bias=False, proj_size=1)
layer.weight_ih_l0.assign(jt.zeros((8, 1)))
layer.weight_hh_l0.assign(jt.zeros((8, 1)))
layer.weight_hr_l0.assign(jt.array([[1., 0.]]))
x = jt.zeros((2, 1, 1))
h0 = jt.zeros((1, 1, 1))
c0 = jt.array([[[4., -4.]]])
output, (hn, cn) = layer(x, (h0, c0))
assert list(output.shape) == [2, 1, 1]
assert list(hn.shape) == [1, 1, 1] and list(cn.shape) == [1, 1, 2]
expected = 0.5 * np.tanh([2., 1.])
np.testing.assert_allclose(output.numpy()[:, 0, 0], expected, rtol=1e-5)
np.testing.assert_allclose(hn.numpy()[0, 0, 0], expected[-1], rtol=1e-5)
np.testing.assert_allclose(cn.numpy(), [[[1., -1.]]])
print(cn.numpy().tolist())
```
