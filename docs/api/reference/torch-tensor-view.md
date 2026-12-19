# torch.Tensor.view

`torch.Tensor.view(*shape)`

<!-- implementation -->

在同一块存储上用新的形状访问元素。适合拆分一个特征轴，例如用 `x.view(B, T, heads, width)` 把长度为 `heads*width` 的末轴拆成头数和每个头的宽度。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*shape` | 整数或整数序列 | 必填 | 逐个传入新尺寸或传入一个形状元组。允许一个 `-1` 由元素总数推断。 |

## 返回值与步长

按形状调用时返回共享存储的 `torch.Tensor`，保持数据类型、设备和逻辑元素顺序。通过任一视图原地修改共享的值，另一方也会看到变化。需要独立副本时调用 `clone()`。

元素总数必须一致。连续输入可以按任意有效形状拆分或合并。对于非连续输入，能否合并相邻轴取决于步长。两个长度都大于 1 的相邻轴通常需要满足 `stride[i] == size[i+1] * stride[i+1]` 才能合并。插入长度为 1 的轴仍可能成功。

步长不兼容时，兼容层抛出 `RuntimeError`。允许复制时可调用 [reshape](torch-tensor-reshape.md)，也可先用 [contiguous](torch-tensor-contiguous.md) 整理存储。另一个调用形式 `x.view(torch.int32)` 按指定类型重新解释字节。要把数值转换为整数，使用 `x.to(torch.int32)`。

## 示例

转置后形状为 `(3, 2)`，步长为 `(1, 3)`。可以在开头加一维并保留共享存储，但不能直接把两轴合成一维。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1, 2, 3], [4, 5, 6]], device="cpu")
t = x.transpose(0, 1)
v = t.view(1, 3, 2)
assert tuple(v.shape) == (1, 3, 2)
assert v.data_ptr() == x.data_ptr()
assert v.tolist() == [[[1, 4], [2, 5], [3, 6]]]
try:
    t.view(-1)
except RuntimeError as error:
    assert "stride" in str(error)
else:
    raise AssertionError("Expected incompatible strides")
flat = t.contiguous().view(-1)
assert flat.tolist() == [1, 4, 2, 5, 3, 6]
print(flat.tolist())
```
