# torch.full

`torch.full(size, fill_value, *, out=None, dtype=None, layout=None, device=None, requires_grad=False, pin_memory=False)`

<!-- implementation -->

创建指定形状的张量，将每个位置设为同一个常数。可用整数初始化类别标签，或用浮点数设置样本权重。若要沿用已有张量的形状和类型，可用 [`full_like`](torch-full-like.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `size` | int 或整数序列 | 必填 | 各维长度均须非负。可传入 `x.shape`。形状 `()` 产生标量。 |
| `fill_value` | 数值或 bool | 必填 | 每个位置要填入的常数。也可传入有数据且不需要梯度的零维张量。 |
| `out` | Tensor 或 None | `None` | 将结果写入形状与 `size` 一致的缓冲区并返回该对象。启用梯度跟踪时，缓冲区本身不能需要梯度。 |
| `dtype` | torch.dtype 或 None | `None` | 默认按填充值推断。有 `out` 时沿用其类型，显式指定时须与它一致。 |
| `layout` | torch.layout 或 None | `None` | 仅支持 `None` 和 `torch.strided`。 |
| `device` | str、torch.device 或 None | `None` | 默认使用当前默认设备。有 `out` 时沿用其设备，显式指定时须与它一致。 |
| `requires_grad` | bool | `False` | 设为 `True` 时结果须为浮点或复数张量。 |
| `pin_memory` | bool | `False` | 为非空 CPU 张量请求页锁定内存。仅使用 CPU 时可能只设置兼容标记，未实际锁定内存。 |

## 返回值与类型推断

创建形状为 `size` 的叶子张量，或返回填充后的 `out`。传入形状不符的 `out` 会触发 `NotImplementedError`。原生 [`jittor.full`](full.md) 的参数名是 `shape` 和 `val`，默认使用 `float32`。兼容层根据填入的 Python 数值选择类型。

| 填充值 | 默认结果类型 |
|---|---|
| `True` 或 `False` | `torch.bool` |
| 整数，如 `2` | `torch.int64` |
| 浮点数，如 `2.0` | `torch.get_default_dtype()` |
| 复数 | 默认浮点类型为 `float32` 时用 `complex64`，为 `float64` 时用 `complex128`。其他默认浮点类型需要显式指定复数类型。 |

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
buffer = torch.empty_like(weights)
assert torch.full((3,), 0.5, out=buffer) is buffer
assert buffer.tolist() == weights.tolist()
print(labels.tolist(), weights.tolist())
```

```text
[-100, -100, -100] [0.5, 0.5, 0.5]
```
