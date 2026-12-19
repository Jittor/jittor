# torch.Tensor.to

`torch.Tensor.to(*args, **kwargs)`

<!-- implementation -->

把张量转换到目标设备或数据类型。常用形式包括 `x.to(torch.float32)`、`x.to(device="cpu", dtype=torch.float64)` 和 `x.to(other)`。最后一种沿用另一个张量的设备和类型，元素值和形状仍来自 x。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 类型、设备或参考张量 | 无 | 可传入 `torch.dtype`、设备字符串、`torch.device`、设备索引或参考张量。传整数值会被当作加速器索引，指定整数类型时请传 `torch.int64` 等类型对象。 |
| `**kwargs` | 关键字参数 | 无 | 接受 `device`、`dtype`、`copy`、`memory_format` 和 `non_blocking`。未识别的关键字触发 `TypeError`。 |

## 返回值与转换选项

返回形状相同的 `torch.Tensor`。未要求改变的设备或类型通常沿用原值。转换可能改变精度，降为整数时会丢失小数部分。

- `copy` 默认为 `False`，若设备、类型和布局均符合要求，可以返回原对象。即使目标与输入相同，也可传入 `copy=True` 要求独立存储。
- `memory_format` 可指定 `torch.preserve_format`、`torch.contiguous_format` 或用于五维输入的 `torch.channels_last_3d`。
- 当前兼容层接收 `non_blocking`，但没有用这个参数切换传输方式。请勿据此推断传输与计算发生重叠。

## 示例

用一个标量作为类型和设备的参考，把整数矩阵转为 FP32。再请求同类型副本，检查数值和存储地址。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64, device="cpu")
reference = torch.tensor(0., dtype=torch.float32, device="cpu")
y = x.to(reference)
z = y.to(device="cpu", dtype=torch.float32, copy=True)
assert y.sync().location() == z.sync().location() == "cpu"
assert tuple(y.shape) == (2, 2) and y.dtype == z.dtype == torch.float32
assert y.tolist() == z.tolist() == [[1., 2.], [3., 4.]]
assert x.dtype == torch.int64 and z.data_ptr() != y.data_ptr()
print(y.tolist())
```
