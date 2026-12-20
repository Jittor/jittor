# jittor.nn.RNN

`class jittor.nn.RNN(input_size: int, hidden_size: int, num_layers: int = 1, nonlinearity: str = 'tanh', bias: bool = True, batch_first: bool = False, dropout: float = 0, bidirectional: bool = False) -> None`

<!-- implementation -->

用同一组权重逐步读取序列。每一步将当前输入和上一隐藏状态分别做线性变换，相加后应用激活函数。需要自行控制何时更新状态时，可用单步版 [RNNCell](rnn-cell.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input_size` | int | 必填 | 每个时间步的输入特征数 I，等于输入的最后一维。 |
| `hidden_size` | int | 必填 | 每个方向的隐藏状态宽度 H。 |
| `num_layers` | int | `1` | 循环层数 L。上层逐步读取前一层的输出序列。 |
| `nonlinearity` | str | `'tanh'` | 隐藏状态的激活函数，可选 `'tanh'` 或 `'relu'`。 |
| `bias` | bool | `True` | 为输入和上一隐藏状态的线性变换分别添加偏置。 |
| `batch_first` | bool | `False` | 设为 `True` 时，三维输入和输出序列以批量轴开头。状态轴顺序保持不变。 |
| `dropout` | float | `0` | 训练时相邻循环层之间的丢弃概率。单层时没有层间丢弃。 |
| `bidirectional` | bool | `False` | 增加独立的反向递推，将两个方向的结果沿特征轴拼接。 |

## 调用与返回

`output, hn = layer(x, h0)`。输入和状态都用 `jt.Var`，建议从 FP32 开始。省略 `h0` 时所有层和方向从零开始。记 T 为时间步数，B 为批量大小，单向时 D 为 1，双向时 D 为 2。

| 布局 | 输入 x | 顶层序列 output | 初始状态 h0 和最终状态 hn |
|---|---|---|---|
| 默认 | `(T, B, I)` | `(T, B, D*H)` | `(L*D, B, H)` |
| `batch_first=True` | `(B, T, I)` | `(B, T, D*H)` | `(L*D, B, H)` |
| 单条无批量序列 | `(T, I)` | `(T, D*H)` | `(L*D, H)` |

双向时，从 0 开始编号的第 k 层使用状态索引 `2*k` 和 `2*k+1`，依次为正向和反向。输出按原时间顺序排列，每步的前 H 个特征来自正向，后 H 个来自反向。整条序列的两个终态在 `hn[-2]` 和 `hn[-1]`。

## 可学习参数

首层的 `weight_ih_l0` 为 `(H, I)`，更高层的输入权重为 `(H, D*H)`。各层的循环权重如 `weight_hh_l0` 为 `(H, H)`。两组可选偏置各长 H。反向参数名追加 `_reverse`。

## 示例

让两个方向都累加正数。正向输出是前缀和，反向输出是后缀和。反向终态在原始时间轴的第一步，因此直接取 `output[-1]` 会漏掉它。

```python
import jittor as jt
import numpy as np
from jittor import nn

jt.flags.use_cuda = 0
layer = nn.RNN(1, 1, nonlinearity="relu", bias=False, bidirectional=True)
for weight in layer.parameters():
    weight.assign(jt.ones((1, 1)))
x = jt.array([[[1.]], [[2.]], [[4.]]])
output, hn = layer(x)
assert list(output.shape) == [3, 1, 2]
assert list(hn.shape) == [2, 1, 1]
np.testing.assert_allclose(output.numpy()[:, 0], [[1, 7], [3, 6], [7, 4]])
np.testing.assert_allclose(hn.numpy()[:, 0, 0], [7, 7])
print(output.numpy()[:, 0].tolist())
```
