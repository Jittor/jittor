# jittor.nn.GRUCell

`class jittor.nn.GRUCell(input_size, hidden_size, bias=True)`

<!-- implementation -->

用当前输入和旧隐藏状态计算一步门控更新。需要在每一步决定哪些样本继续更新，或将输出反馈到下一步输入时，可以在自己的循环中调用这个单元。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input_size` | int | 必填 | 每个时间步的输入特征数 I，等于输入的最后一维。 |
| `hidden_size` | int | 必填 | 每个样本的隐藏状态宽度 H。 |
| `bias` | bool | `True` | 为输入和上一隐藏状态的线性变换分别添加偏置。 |

## 调用与返回

`h_next = cell(x_t, h)`。输入 `x_t` 是形状为 `(B, I)` 的 `jt.Var`，B 为批量大小。上一状态和返回状态都是 `(B, H)`，建议先使用 FP32。省略第二个参数时从零状态开始，后续步骤需显式传回 `h_next`。

第二个参数是一个张量。这里没有额外的记忆状态，也没有层或方向轴。从 [GRU](gru.md) 的批量终态 `hn` 中取某一层的某个方向时，先选择第一维的相应索引，例如双向顶层的正向状态为 `hn[-2]`。

## 可学习参数与更新

`weight_ih` 为 `(3*H, I)`，`weight_hh` 为 `(3*H, H)`。两组可选偏置各长 `3*H`。输入和状态各做一次线性变换并加上各自偏置，结果沿特征轴依次拆成重置、更新和候选三段，记作 `(ir, iz, inew)` 与 `(hr, hz, hnew)`。

- 重置门 `r = sigmoid(ir + hr)`，更新门 `z = sigmoid(iz + hz)`。
- 候选值 `n = tanh(inew + r * hnew)`。重置门乘在隐藏状态经过线性变换后的候选分量上。
- 新状态 `h_next = n + z * (h - n)`。更新门越接近 1，保留的旧状态越多。

## 示例

两组门的输入都为零，门值均为 0.5。候选值为 `tanh(-1 + 0.5 * 2) = 0`，最后保留一半的旧状态。

```python
import jittor as jt
import numpy as np
from jittor import nn

jt.flags.use_cuda = 0
cell = nn.GRUCell(1, 1, bias=False)
cell.weight_ih.assign(jt.array([[0.], [0.], [1.]]))
cell.weight_hh.assign(jt.array([[0.], [0.], [2.]]))
x = jt.array([[-1.]])
h = jt.array([[1.]])
h_next = cell(x, h)
assert list(h_next.shape) == [1, 1]
np.testing.assert_allclose(h_next.numpy(), [[0.5]], atol=1e-6)
print(h_next.numpy().tolist())
```
