# torch.full

`torch.full(*args, **kwargs)`

<!-- implementation -->

创建指定形状的张量，将每个位置设为同一个常数。可用整数初始化类别标签，或用浮点数设置样本权重。若要沿用已有张量的形状和类型，可用 [`full_like`](torch-full-like.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 依次传入 `size` 和 `fill_value`。多维形状应合成一个参数，例如 `full((2, 3), 7)`。 |
| `**kwargs` | 关键字参数 | 无 | 可使用 `full(size=(2, 3), fill_value=7)`，或只把填充值写成关键字。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `size` | int 或整数序列 | 必填 | 各维长度均须非负。可传入 `x.shape`。形状 `()` 产生标量。 |
| `fill_value` | 数值或 bool | 必填 | 用于填充每个元素的标量，会转换为结果类型。建议使用 Python 标量。 |
| `dtype` | torch.dtype 或 None | `None` | 省略或显式传 `None` 时，根据填充值推断类型。指定类型时，确保该类型能表示填充值。 |
| `device` | str、torch.device 或 None | `None` | 默认使用当前默认设备。可显式指定 `"cpu"`。 |
| `requires_grad` | bool | `False` | 设为 `True` 创建记录梯度的新叶子张量，结果须为浮点或复数类型。 |
| `pin_memory` | bool | `False` | 为非空 CPU 张量请求页锁定内存。仅使用 CPU 时可能只设置兼容标记，未实际锁定内存。 |

当前兼容层忽略 `out`、`layout`、`memory_format`、`non_blocking`。传入 `out` 不会写入指定缓冲区。

## 返回值与类型推断

返回形状为 `size` 的新叶子张量。原生 [`jittor.full`](full.md) 的参数名是 `shape` 和 `val`，默认使用 `float32`。兼容层根据填入的 Python 数值选择类型。

| 填充值 | 默认结果类型 |
|---|---|
| `True` 或 `False` | `torch.bool` |
| 整数，如 `2` | `torch.int64` |
| 浮点数，如 `2.0` | `torch.get_default_dtype()` |
| 复数 | 默认浮点类型为 `float64` 时用 `complex128`，其他情况用 `complex64` |

## 示例：生成未标注的位置和初始权重

用 `-100` 标记尚未填写的标签，浮点权重单独指定精度。两个结果形状相同，类型不同。

```python
from jittor.compat.shim import activate
activate()
import torch

labels = torch.full(size=(3,), fill_value=-100, device="cpu")
weights = torch.full(labels.shape, 0.5, dtype=torch.float32, device="cpu")
assert labels.sync().location() == weights.sync().location() == "cpu"
assert labels.dtype == torch.int64 and labels.tolist() == [-100, -100, -100]
assert weights.dtype == torch.float32 and weights.tolist() == [0.5, 0.5, 0.5]
print(labels.tolist(), weights.tolist())
```

```text
[-100, -100, -100] [0.5, 0.5, 0.5]
```
