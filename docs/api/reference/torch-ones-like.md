# torch.ones_like

`torch.ones_like(*args, **kwargs)`

<!-- implementation -->

创建与参考张量形状相同的全一张量。可以把变长序列的每个位置先标记为有效，或者为每项损失设置相同的初始权重。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 把参考张量放在第一个位置，例如 `ones_like(x)`。 |
| `**kwargs` | 关键字参数 | 无 | 按名称传入构造选项。当前原生参考参数名为 `x`，使用 `input=` 会引发 `TypeError`。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | Tensor | 必填 | 提供形状和默认类型。各位置的取值不影响结果。 |
| `dtype` | torch.dtype 或 None | `None` | 省略或传 `None` 时沿用 `x.dtype`。指定 `torch.bool` 时每一项为 `True`。 |
| `device` | str、torch.device 或 None | `None` | 默认跟随按位置传入的参考张量，可显式指定其他设备。 |
| `requires_grad` | bool | `False` | 设为 `True` 创建记录梯度的新叶子张量，结果须为浮点或复数类型。 |
| `pin_memory` | bool | `False` | 为非空 CPU 张量请求页锁定内存。仅使用 CPU 时可能只设置兼容标记，未实际锁定内存。 |

当前兼容层忽略 `out`、`layout`、`memory_format`、`non_blocking`。传入 `out` 不会写入指定缓冲区。

## 返回值与类型转换

返回独立的叶子张量，形状为 `x.shape`。默认不记录梯度，且不会继承参考张量的求导历史。改变结果不会改变参考张量。

原生 [`jittor.ones_like`](ones-like.md) 只接受一个张量。兼容层允许额外指定 `dtype`，在构造后按需转换类型。若需要直接指定形状可用 [`ones`](torch-ones.md)，其他常数可用 [`full_like`](torch-full-like.md)。

## 示例：从类别编号创建权重和掩码

整数类别编号提供批次形状，权重用浮点数，掩码用布尔值。

```python
from jittor.compat.shim import activate
activate()
import torch

ids = torch.tensor([[4, 1], [2, 0]], dtype=torch.int64, device="cpu")
weights = torch.ones_like(ids, dtype=torch.float32)
mask = torch.ones_like(ids, dtype=torch.bool)
assert weights.sync().location() == mask.sync().location() == "cpu"
assert tuple(weights.shape) == (2, 2) and weights.dtype == torch.float32
assert weights.tolist() == [[1., 1.], [1., 1.]]
assert mask.dtype == torch.bool and mask.tolist() == [[True, True], [True, True]]
print(mask.tolist())
```

```text
[[True, True], [True, True]]
```
