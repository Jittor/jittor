# torch.ones

`torch.ones(*args, **kwargs)`

<!-- implementation -->

创建给定形状的全一张量。可以用它初始化乘法系数，或将类型设为 `torch.bool` 来表示所有位置都有效。已有参考张量时可用 [`ones_like`](torch-ones-like.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 传入多个维度，如 `ones(2, 3)`，或一个形状，如 `ones((2, 3))`。 |
| `**kwargs` | 关键字参数 | 无 | 省略位置参数时可以用 `size=` 传入形状。建议按名称指定类型、设备和梯度选项。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `size` | int 或整数序列 | 空元组 | 每个维度的长度须非负。整数表示向量长度，空元组 `()` 表示标量。 |
| `dtype` | torch.dtype 或 None | `None` | 省略或传 `None` 时使用 `torch.get_default_dtype()`。整型结果每项为 1，布尔结果每项为 `True`。 |
| `device` | str、torch.device 或 None | `None` | 默认使用当前默认设备。可显式指定 `"cpu"`。 |
| `requires_grad` | bool | `False` | 设为 `True` 创建记录梯度的新叶子张量，结果须为浮点或复数类型。 |
| `pin_memory` | bool | `False` | 为非空 CPU 张量请求页锁定内存。仅使用 CPU 时可能只设置兼容标记，未实际锁定内存。 |

当前兼容层忽略 `out`、`layout`、`memory_format`、`non_blocking`。传入 `out` 不会写入指定缓冲区。

## 返回值与形状

返回独立的新张量。`torch.ones(1)` 是长度为 1 的向量，`torch.ones(())` 是零维标量。形状中包含零时，元素总数为零。负维度会引发 `RuntimeError`。

原生 [`jittor.ones`](ones.md) 默认类型为 `float32`。兼容层会读取 Torch 的默认浮点类型。需要其他常数时可直接用 [`full`](torch-full.md)。

## 示例：按特征初始化缩放系数

每个特征一个系数。形状 `(1, 3)` 可广播到两行输入，初始值为 1 时不改变任何数值。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[2., 3., 4.], [5., 6., 7.]], device="cpu")
scale = torch.ones(size=(1, 3), dtype=x.dtype, device="cpu")
assert scale.sync().location() == "cpu" and tuple(scale.shape) == (1, 3)
assert scale.tolist() == [[1., 1., 1.]]
assert (x * scale).tolist() == x.tolist()
print(scale.tolist())
```

```text
[[1.0, 1.0, 1.0]]
```
