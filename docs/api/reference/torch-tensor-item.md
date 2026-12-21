# torch.Tensor.item

`torch.Tensor.item()`

<!-- implementation -->

把恰好含一个元素的张量读成 Python 标量。常用于记录损失、显示计数或在 Python 中判断条件。

## 参数

无需参数。

## 返回值与读取时机

元素总数必须为 1，形状可以是 `()`、`(1,)`、`(1, 1)` 等。空张量和含多个元素的张量会报错。要读取一批预测的平均值，可以先用 `scores.mean().item()`。若要保留全部元素，可用 [numpy](torch-tensor-numpy.md)。

| 张量元素类型 | Python 返回类型 |
|---|---|
| 布尔值 | `bool` |
| 整数 | `int` |
| 浮点数 | `float` |
| 复数 | `complex` |

读取时可能需要等待计算完成。兼容层可以读取一个标量而保留张量及其别名原来的设备位置。训练时保留损失张量用于 `backward()`，从 `item()` 得到的 Python 数值没有求导路径。

## 示例

先用一个元素的张量计算损失，再读取用于日志的数值。反向传播仍从原来的损失张量开始。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[3.]], device="cpu", requires_grad=True)
loss = (x * x).sum()
logged = loss.item()
assert loss.sync().location() == "cpu"
assert isinstance(logged, float) and logged == 9.0
assert x.item() == 3.0
loss.backward()
assert x.grad.tolist() == [[6.]]
print(logged, x.grad.tolist())
```
