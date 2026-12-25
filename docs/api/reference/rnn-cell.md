# jittor.nn.RNNCell

`class jittor.nn.RNNCell(input_size, hidden_size, bias=True, nonlinearity='tanh')`

<!-- implementation -->

对同一批样本执行一次循环更新。每次调用读取一个时间步。把单元建在循环外，逐步传回上一步的隐藏状态，就能在相邻时间步之间插入自己的处理逻辑。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input_size` | int | 必填 | 每个时间步的输入特征数 I，等于输入的最后一维。 |
| `hidden_size` | int | 必填 | 每个样本的隐藏状态宽度 H。 |
| `bias` | bool | `True` | 为输入和上一隐藏状态的线性变换分别添加偏置。 |
| `nonlinearity` | str | `'tanh'` | 隐藏状态的激活函数，可选 `'tanh'` 或 `'relu'`。 |

## 调用与返回

`h_next = cell(x_t, h)`。输入 `x_t` 为 `(B, I)`，旧状态 `h` 和返回的 `h_next` 均为 `(B, H)`。B 为批量大小，单个样本也保留这个轴。推荐先使用 FP32 的 `jt.Var`。省略 `h` 时本次调用从零开始，单元不会自动记住上次的输出。

若源序列为 `(T, B, I)`，每步传入 `x[t]`。若为 `(B, T, I)`，则传入 `x[:, t, :]`。需要多层或双向处理整段序列时，可直接使用 [RNN](rnn.md)。单元的状态没有额外的层或方向轴。

## 可学习参数

激活前的结果为 `x_t @ weight_ih.T + h @ weight_hh.T`，启用偏置时再加上 `bias_ih` 和 `bias_hh`。输入权重为 `(H, I)`，循环权重为 `(H, H)`，两组偏置各长 H。调用时只返回激活后的隐藏状态。

## 示例

两个样本各走两步。把两个权重都设为 1，更新变成 `relu(x_t + h)`。第二个样本第一步得到 0，第二步从 0 加到 4。

```python
import jittor as jt
import numpy as np
from jittor import nn

jt.flags.use_cuda = 0
cell = nn.RNNCell(1, 1, bias=False, nonlinearity="relu")
cell.weight_ih.assign(jt.ones((1, 1)))
cell.weight_hh.assign(jt.ones((1, 1)))
x = jt.array([[[1.], [-2.]], [[2.], [4.]]])
h = None
steps = []
for t in range(x.shape[0]):
    h = cell(x[t], h)
    steps.append(h)
out = jt.stack(steps, dim=0)
assert list(out.shape) == [2, 2, 1]
np.testing.assert_allclose(out.numpy()[:, :, 0], [[1, 0], [3, 4]])
print(h.numpy().tolist())
```
