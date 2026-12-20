# jittor.nn.GRU

`class jittor.nn.GRU(input_size: int, hidden_size: int, num_layers: int = 1, bias: bool = True, batch_first: bool = False, dropout: float = 0, bidirectional: bool = False) -> None`

<!-- implementation -->

用门控循环单元处理序列。重置门控制旧状态如何参与候选值计算，更新门控制保留多少旧状态。每层每个方向只需传递一个隐藏状态，适合在连续片段之间传递上下文。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input_size` | int | 必填 | 每个时间步的输入特征数 I，等于输入的最后一维。 |
| `hidden_size` | int | 必填 | 每个方向的隐藏状态宽度 H。 |
| `num_layers` | int | `1` | 循环层数 L。上层逐步读取前一层的输出序列。 |
| `bias` | bool | `True` | 为输入和上一隐藏状态的线性变换分别添加偏置。 |
| `batch_first` | bool | `False` | 设为 `True` 时，三维输入和输出序列以批量轴开头。状态轴顺序保持不变。 |
| `dropout` | float | `0` | 训练时相邻循环层之间的丢弃概率。单层时没有层间丢弃。 |
| `bidirectional` | bool | `False` | 增加独立的反向递推，将两个方向的结果沿特征轴拼接。 |

## 调用与返回

`output, hn = layer(x, h0)`。省略 `h0` 时初值为零。输入和状态是 `jt.Var`，可先使用 FP32。T 表示时间步数，B 表示批量大小，D 为方向数，单向取 1，双向取 2。

| 布局 | 输入 x | 顶层每步输出 output | 状态 h0、hn |
|---|---|---|---|
| 默认 | `(T, B, I)` | `(T, B, D*H)` | `(L*D, B, H)` |
| `batch_first=True` | `(B, T, I)` | `(B, T, D*H)` | `(L*D, B, H)` |
| 无批量轴 | `(T, I)` | `(T, D*H)` | `(L*D, H)` |

双向状态按层排列，每层先正向、后反向。两层时 `hn` 依次保存底层正向、底层反向、顶层正向和顶层反向。每步输出沿最后一维先放正向再放反向。顶层反向终态对应原序列的第一步。

单向模型分段处理同一批样本时，把 `hn` 作为下一段的第二个参数，保持样本顺序一致。只传 `output` 的最后一步会丢失下面各层的状态。双向模型还需要未来的输入，逐段向前传状态无法复现整段的反向计算。

## 可学习参数

`weight_ih_l0` 的形状为 `(3*H, I)`，更高层的输入宽度为 `D*H`。`weight_hh_l0` 的形状为 `(3*H, H)`。两组可选偏置各长 `3*H`。参数按重置门、更新门、候选值分成三段，反向参数名追加 `_reverse`。单步计算见 [GRUCell](gru-cell.md)。

## 示例

两层的初始状态分别为 4 和 8。权重全为零且无偏置，更新门等于 0.5，候选值为 0。每一步都将各层状态减半，序列输出只显示第二层。

```python
import jittor as jt
import numpy as np
from jittor import nn

jt.flags.use_cuda = 0
layer = nn.GRU(1, 1, num_layers=2, batch_first=True, bias=False)
for weight in layer.parameters():
    weight.assign(jt.zeros(weight.shape))
x = jt.zeros((1, 2, 1))
h0 = jt.array([[[4.]], [[8.]]])
output, hn = layer(x, h0)
assert list(output.shape) == [1, 2, 1]
assert list(hn.shape) == [2, 1, 1]
np.testing.assert_allclose(output.numpy(), [[[4.], [2.]]])
np.testing.assert_allclose(hn.numpy(), [[[1.]], [[2.]]])
print(hn.numpy().reshape(-1).tolist())
```
