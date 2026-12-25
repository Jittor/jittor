# jittor.nn.LSTMCell

`class jittor.nn.LSTMCell(input_size, hidden_size, bias=True)`

<!-- implementation -->

用一个时间步的输入更新隐藏状态 h 和记忆状态 c。每次都能直接读取这两种状态，适合在循环中检查记忆变化或根据任务条件重置部分样本。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input_size` | int | 必填 | 每个时间步的输入特征数 I，等于输入的最后一维。 |
| `hidden_size` | int | 必填 | 记忆状态的宽度 H，每组门也有 H 个分量。 |
| `bias` | bool | `True` | 为输入和上一隐藏状态的线性变换分别添加偏置。 |

## 调用与返回

`h_next, c_next = cell(x_t, (h, c))`。输入 `x_t` 是形状为 `(B, I)` 的 `jt.Var`，B 为批量大小。新旧隐藏状态和记忆状态均为 `(B, H)`。建议先使用 FP32。单样本也保留批量轴。

首次只传 `x_t` 时两个状态都从零开始。下一步将返回的两个张量按原顺序打包成一个元组传回。若只保存 `h_next`，就无法延续上一步的记忆。

处理整个序列时，[LSTM](lstm.md) 返回 `output, (hn, cn)`。这个单元直接返回 `(h_next, c_next)`，没有单独的序列输出、层轴、方向轴或投影。可把每步的 `h_next` 收集起来，用 `jt.stack(steps, dim=0)` 得到 `(T, B, H)`。

## 可学习参数与更新

`weight_ih` 和 `weight_hh` 的形状分别为 `(4*H, I)` 和 `(4*H, H)`，两组可选偏置各长 `4*H`。两路线性变换相加后，结果沿特征轴分成输入门 i、遗忘门 f、候选记忆 g、输出门 o。三个门使用 sigmoid，候选记忆使用 tanh。

先计算 `c_next = f * c + i * g`，再计算 `h_next = o * tanh(c_next)`。因此输出门可以改变当前可见的隐藏状态，同时保留记忆供下一步使用。

## 示例

只有候选记忆读取输入，三个门均为 0.5。第一步写入 `0.5 * tanh(1)`，第二步输入为零，记忆保留一半。

```python
import jittor as jt
import numpy as np
from jittor import nn

jt.flags.use_cuda = 0
cell = nn.LSTMCell(1, 1, bias=False)
cell.weight_ih.assign(jt.array([[0.], [0.], [1.], [0.]]))
cell.weight_hh.assign(jt.zeros((4, 1)))
h1, c1 = cell(jt.ones((1, 1)))
h2, c2 = cell(jt.zeros((1, 1)), (h1, c1))
expected = 0.5 * np.tanh(1.0)
assert list(h2.shape) == list(c2.shape) == [1, 1]
np.testing.assert_allclose(c1.numpy(), [[expected]], rtol=1e-5)
np.testing.assert_allclose(c2.numpy(), [[expected / 2]], rtol=1e-5)
np.testing.assert_allclose(h2.numpy(), [[0.5 * np.tanh(expected / 2)]], rtol=1e-5)
print(c2.numpy().round(4).tolist())
```
