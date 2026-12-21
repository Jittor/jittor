---
jupytext:
  formats: md:myst,ipynb
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.17.3
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 分段处理序列，正确传递 GRU 和 LSTM 状态

假设三台传感器都在持续发送数据。每台先传来两个时间步，随后又传来三个。模型能否在第二次调用时接着上次的位置计算？这节课把整段计算作为对照，逐项检查分段后的输出、状态和样本顺序。

本课在 CPU 上运行，所有序列等长。需要了解门控循环网络原理时，先读[循环网络](rnn.md)。这里使用评估模式并关闭梯度记录，关注推理时如何保存状态。

## 先确定三根轴的意义

输入形状为 `(3, 5, 1)`，表示三个样本、五个时间步和一个输入特征。构造两层 GRU，每层为每个样本维护三个隐藏值。`batch_first=True` 把输入和输出的批次轴放在最前面。状态仍然把层放在最前面。

```{code-cell} ipython3
import numpy as np
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
jt.set_global_seed(2026)
x = jt.array([[[0.], [1.], [2.], [3.], [4.]],
              [[2.], [2.], [0.], [3.], [1.]],
              [[4.], [3.], [2.], [1.], [0.]]])
model = nn.GRU(input_size=1, hidden_size=3, num_layers=2, batch_first=True)
model.eval()
with jt.no_grad():
    full, final = model(x)
assert tuple(full.shape) == (3, 5, 3)
assert tuple(final.shape) == (2, 3, 3)
np.testing.assert_allclose(full.numpy()[:, -1], final.numpy()[-1], atol=1e-6)
print(tuple(full.shape), tuple(final.shape))
```

| 变量 | 形状 | 从哪个角度看结果 |
|---|---|---|
| `full` | `(3, 5, 3)` | 顶层在每个时间步的输出 |
| `final` | `(2, 3, 3)` | 两层在最后一个时间步的状态 |
| `final[-1]` | `(3, 3)` | 顶层终态，和 `full[:, -1]` 相同 |

如果只取 `full[:, -1]`，底层状态就丢失了。用它接着处理下一段无法恢复完整的两层网络。

## 沿时间轴切开，再接上状态

对每个样本都在第二个时间步后切开。第一段省略初始状态，默认从零开始。把它返回的完整状态传入第二段。重新拼接输出时选第 1 维，也就是时间轴。

```{code-cell} ipython3
with jt.no_grad():
    prefix, state = model(x[:, :2])
    suffix, carried = model(x[:, 2:], state)
    restored = jt.concat([prefix, suffix], dim=1)
np.testing.assert_allclose(restored.numpy(), full.numpy(), atol=1e-6)
np.testing.assert_allclose(carried.numpy(), final.numpy(), atol=1e-6)
print("max error", np.abs(restored.numpy() - full.numpy()).max())
```

两个断言各有用途。第一个检查所有时间步的输出，第二个检查所有层的终态。模型参数保持不变且本例没有随机丢弃，结果应在浮点容差内一致。

## 检查重置状态和交换样本的影响

对于同一条连续记录，省略上一段状态等于忘掉前两个读数。另一方面，如果第二段按相反顺序到达，需要把状态中的样本也按相同顺序排列。输入的批次轴是 0，状态的批次轴是 1。

```{code-cell} ipython3
with jt.no_grad():
    restarted, _ = model(x[:, 2:])
    swapped, _ = model(x[::-1, 2:], state[:, ::-1, :])
np.testing.assert_allclose(swapped.numpy()[::-1], suffix.numpy(), atol=1e-6)
difference = np.abs(restarted.numpy() - suffix.numpy()).max()
assert difference > 1e-5
print("reset difference", round(float(difference), 5))
```

交换样本并同步交换状态，换回原顺序后应该与对照一致。直接重置的结果会出现可测的差异。在真实服务中，可按传感器标识查找对应的状态。遇到新记录时再从零开始，避免把另一条记录的历史传过来。

## 切换到 LSTM 时保存两份状态

LSTM 返回隐藏状态 `h` 和记忆状态 `c`。两者按这个顺序组成一个元组，一起作为下一次调用的第二个参数。这里使用单层、单向、隐藏宽度为 4 的网络，所以这两个状态的形状都是 `(1, 3, 4)`。

```{code-cell} ipython3
lstm = nn.LSTM(1, 4, batch_first=True)
lstm.eval()
with jt.no_grad():
    whole, (h, c) = lstm(x)
    left, (h1, c1) = lstm(x[:, :2])
    right, (h2, c2) = lstm(x[:, 2:], (h1, c1))
np.testing.assert_allclose(right.numpy(), whole.numpy()[:, 2:], atol=1e-6)
np.testing.assert_allclose(h2.numpy(), h.numpy(), atol=1e-6)
np.testing.assert_allclose(c2.numpy(), c.numpy(), atol=1e-6)
print(tuple(h.shape), tuple(c.shape))
```

代码分别核对了第二段的输出和两个终态。不要根据输出张量推算记忆状态。使用带投影的 LSTM 时，两份状态最后一维的大小还可能不同。

## 双向模型的两个终态在哪一步？

双向 GRU 的正向分支从左往右读，反向分支从右往左读。若要给整段序列做分类，可以把两个方向的终态拼在一起。正向终态位于原序列最后一步，反向终态位于原序列第一步。

```{code-cell} ipython3
both = nn.GRU(1, 3, batch_first=True, bidirectional=True)
both.eval()
with jt.no_grad():
    outputs, end = both(x)
    from_states = jt.concat([end[0], end[1]], dim=1)
    from_steps = jt.concat([outputs[:, -1, :3], outputs[:, 0, 3:]], dim=1)
np.testing.assert_allclose(from_steps.numpy(), from_states.numpy(), atol=1e-6)
assert tuple(outputs.shape) == (3, 5, 6)
assert tuple(from_states.shape) == (3, 6)
print(tuple(outputs.shape), tuple(from_states.shape))
```

结果中 `outputs` 的末维为 6，前 3 项来自正向，后 3 项来自反向。单层网络的 `end[0]` 和 `end[1]` 已经分别取好两个终态。若一条流还在持续到达，反向分支尚未见到后续数据。希望在线处理与整段计算结果相同时，应使用只依赖过去的单向模型。

**迁移到实际数据**　这段代码假设每一行都在同一个位置结束。如果做过右侧补齐，最后一个时间步可能只是补位。对于单向网络，可根据真实长度选出各样本顶层最后一个有效输出。仅给损失加掩码不会撤销补位导致的隐藏状态变化。参见[变长序列合批](variable_length_batches.md)。
