# torch.tensor

`torch.tensor(data, dtype=None, device=None, requires_grad=False, pin_memory=False, **kw)`

<!-- implementation -->

从给定的数值创建一个新的叶子张量。传入已有张量时，兼容层复制其值并断开之前的求导路径。若需要梯度继续传回原张量，用 `x.clone()` 创建保留求导关系的副本，或用 `torch.as_tensor(x)` 在设备和类型相同时复用它。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `data` | 标量、序列、NumPy 数组或 Tensor | 必填 | 要写入的值。嵌套列表或元组在同一层应等长。传 `3` 表示数值 3，创建三个零请用 `torch.zeros(3)`。 |
| `dtype` | torch.dtype 或 None | `None` | 元素类型。默认从数据推断。要对整数数据求导，请在构造时指定浮点类型，例如 `torch.float32`。 |
| `device` | str、torch.device 或 None | `None` | 结果所在设备。张量输入默认沿用源设备，其他数据按当前设备设置创建。要确保结果位于主机内存，请显式传 `"cpu"`。 |
| `requires_grad` | bool | `False` | 设为 `True` 以便在反向传播时为这个新叶子累积梯度。仅浮点和复数类型可用。 |
| `pin_memory` | bool | `False` | 为非空 CPU 数据请求页锁定内存。直接从已有张量构造时传 `True` 会引发 `RuntimeError`。 |
| `**kw` | 额外关键字参数 | 无 | 当前兼容层接收额外关键字，但没有为它们定义构造选项。请使用上面列出的参数，拼错的关键字可能被忽略。 |

## 返回值、形状与类型

返回 `torch.Tensor`，其 `.grad` 初始为 `None`。一个标量的形状为 `()`，单元素列表的形状为 `(1,)`，空列表的形状为 `(0,)`。若传入 `m` 行、每行 `n` 个数的列表，结果形状为 `(m, n)`。

| 未指定 `dtype` 时的输入 | 推断结果 |
|---|---|
| Python 布尔值或纯布尔列表 | `torch.bool` |
| Python 整数或常规整数列表 | `torch.int64` |
| Python 浮点数、浮点列表或空列表 | `torch.get_default_dtype()`，初始为 `torch.float32` |
| Python 复数 | 默认浮点类型为 `float32` 或 `float64` 时分别得到 `complex64` 或 `complex128` |
| 已有张量或支持的 NumPy 数组 | 沿用源类型，包括 NumPy 的 `int64` 和 `float64` |

## 示例：以计算结果为新的求导起点

`x` 来自整数列表，显式转换为浮点类型。用 `2 * x` 的值创建新叶子 `z` 后，对 `z` 的平方和调用 [`backward()`](torch-backward.md)。梯度为 `2 * z`，原来的 `x.grad` 仍为 `None`。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32, device="cpu", requires_grad=True)
z = torch.tensor(2 * x, requires_grad=True)
assert z.is_leaf and z.dtype == torch.float32
assert tuple(z.shape) == (2, 2)
assert z.sync().location() == "cpu"
(z * z).sum().backward()
assert z.grad.tolist() == [[4.0, 8.0], [12.0, 16.0]]
assert x.grad is None
print(z.grad.tolist())
print(x.grad)
```

```text
[[4.0, 8.0], [12.0, 16.0]]
None
```

## 常见问题

- 想把多个同形状张量组成一批，并让梯度传回每个输入时，使用 `torch.stack(items)`。传给 `torch.tensor` 的序列中的张量会脱离原图，单元素张量还会按标量读取。
- `pin_memory=True` 仅对主机数据有意义。空张量和 CUDA 结果不会被锁页。未启用 CUDA 时兼容层可用标记模拟锁页状态，此时 `is_pinned()` 不能证明内存实际已锁页。
