# torch.Tensor.requires_grad_

`torch.Tensor.requires_grad_(v=True)`

<!-- implementation -->

原地切换张量的梯度跟踪状态。要对输入样本求导，在前向计算之前对浮点输入调用 `x.requires_grad_()`。要冻结叶子参数，调用 `p.requires_grad_(False)`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `v` | bool | `True` | 是否在后续计算中对该张量跟踪梯度。当前兼容层的参数名为 `v`，建议按位置传入布尔值。 |

## 返回值与求导范围

返回原张量本身。形状、值、数据类型和设备不变。只有浮点和复数张量具有可用的梯度，处理整数数据时先用 [to](torch-tensor-to.md) 转成浮点类型。

在正常梯度模式下，后续操作会根据当时的跟踪状态建立计算图。开启跟踪无法补录之前关闭时执行的运算。调用方法本身不会计算梯度，也不会清空已有的 `.grad`。需要清除旧梯度时可显式设置 `x.grad = None`。

对已参与求导的非叶子张量调用 `requires_grad_(False)` 会报错。要从中间结果分出独立的求导起点，可用 `y.detach().requires_grad_()`。若要沿原路径继续求导并查看中间梯度，使用 [retain_grad](torch-tensor-retain-grad.md)。

## 示例

从普通输入开启跟踪，对平方和求导。再关闭跟踪，并检查下一次乘法的结果。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([2., -3.], device="cpu")
tracked = x.requires_grad_()
assert tracked is x
assert x.requires_grad and x.is_leaf
(x * x).sum().backward()
assert x.grad.sync().location() == "cpu"
assert x.grad.tolist() == [4., -6.]
x.requires_grad_(False)
y = x * 2
assert not y.requires_grad and y.tolist() == [4., -6.]
print(y.tolist())
```
