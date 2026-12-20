# torch.Tensor.clone

`torch.Tensor.clone(input, *, memory_format=None)`

<!-- implementation -->

复制张量的值，分配独立存储，同时保留自动微分路径。适合需要一份可独立修改的中间结果、又希望后续损失仍能对输入求导的情况。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | torch.Tensor | 实例提供 | 调用 `x.clone()` 时由 `x` 自动提供。 |
| `memory_format` | 内存格式或 None | `None` | 只能按关键字传入。默认尽量保留原布局，也可指定 `torch.preserve_format`、`torch.contiguous_format` 或适用于五维数据的 `torch.channels_last_3d`。 |

## 返回值与存储

返回新的 `torch.Tensor`，保留形状、数据类型、设备和各索引处的值。默认情况下，无重叠且稠密的输入可以保留步长，例如普通矩阵的转置。对于有间隔的切片或存在重叠的展开视图，兼容层将逻辑元素复制到连续存储。

若只需满足连续性要求，使用 [contiguous](torch-tensor-contiguous.md) 可以在布局已经合适时复用原对象。若要保存独立的参数快照并断开梯度，使用 `x.detach().clone()`。单独调用 [detach](torch-tensor-detach.md) 仍会共享存储。

若紧接着要通过另一个分离视图改写原张量，先用 `x.detach().clone().sync()` 完成快照。当前兼容层中尚未执行的复制可能读到修改后的值。参见[快照示例](../../tutorials/gradient_branches.md)。

## 示例

检查副本使用不同的数据地址，再对副本的平方和求导。原始叶子得到梯度 `2*x`。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([1., -3.], device="cpu", requires_grad=True)
y = x.clone()
assert y.sync().location() == "cpu" and y.requires_grad
assert y.data_ptr() != x.data_ptr()
assert y.tolist() == [1., -3.]
(y * y).sum().backward()
assert x.grad.tolist() == [2., -6.]
print(y.tolist(), x.grad.tolist())
```
