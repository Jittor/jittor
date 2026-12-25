# torch.Tensor.numpy

`torch.Tensor.numpy(*, force=False)`

<!-- implementation -->

将整个张量读成主机上的 NumPy 数组，便于绘图、检查预测值或交给 NumPy 分析。当前 Jittor 的 Torch 兼容层返回独立的数组。即使张量已经在 CPU 上，改写这个数组也不会更新原张量。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `force` | bool | `False` | 只能按关键字传入。为 `True` 时在读取之前先调用 `detach()`。兼容层默认也允许直接读取需要梯度的张量。 |

## 返回值与存储

返回 `numpy.ndarray`，形状与张量相同。标量得到形状为 `()` 的零维数组。非连续视图按逻辑索引顺序读取。通常使用对应的 NumPy 类型，`bfloat16` 会转为 `float32`。

读取可能等待尚未完成的计算并把数据传到主机。两种 `force` 设置都不会改变原张量的求导状态，后续 NumPy 运算均不进入自动微分图。只取单个数值时可用 [item](torch-tensor-item.md)。如果还要在图中继续计算，请保留张量本身。

## 示例

把需要梯度的张量分别按两种方式读出。修改数组后，检查原张量和另一份数组仍保留原值。

```python
from jittor.compat.shim import activate
activate()
import torch

import numpy as np

x = torch.tensor([[1., 2.]], dtype=torch.float32, device="cpu", requires_grad=True)
a = x.numpy()
b = x.numpy(force=True)
assert x.sync().location() == "cpu" and x.requires_grad
assert a.shape == b.shape == (1, 2) and a.dtype == np.float32
np.testing.assert_array_equal(a, [[1., 2.]])
a[0, 0] = 99
np.testing.assert_array_equal(b, [[1., 2.]])
assert x.tolist() == [[1., 2.]]
print(a.tolist(), x.tolist())
```
