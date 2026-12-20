# torch.full_like

`torch.full_like(*args, **kwargs)`

<!-- implementation -->

用常数填充一个新张量，按参考张量确定形状和默认类型。适合根据样本数动态创建权重、阈值或缺失值标记。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 第一个位置传入参考张量，第二个位置传入填充值，例如 `full_like(x, -1)`。 |
| `**kwargs` | 关键字参数 | 无 | 也可写 `full_like(x, fill_value=-1)`。当前不接受 `input=`，请按位置提供参考张量。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | Tensor | 必填 | 提供结果形状和默认类型。 |
| `fill_value` | 数值或 bool | 必填 | 将此标量转换为目标类型并写入每个元素。 |
| `dtype` | torch.dtype 或 None | `None` | 省略或显式传 `None` 时沿用 `x.dtype`。填充值本身不会改变默认结果类型。 |
| `device` | str、torch.device 或 None | `None` | 默认跟随按位置传入的参考张量，可显式指定其他设备。 |
| `requires_grad` | bool | `False` | 设为 `True` 创建记录梯度的新叶子张量，结果须为浮点或复数类型。 |
| `pin_memory` | bool | `False` | 为非空 CPU 张量请求页锁定内存。仅使用 CPU 时可能只设置兼容标记，未实际锁定内存。 |

当前兼容层忽略 `out`、`layout`、`memory_format`、`non_blocking`。传入 `out` 不会写入指定缓冲区。

## 返回值与类型选择

返回形状为 `x.shape` 的新叶子张量。结果与参考张量分开存储，默认关闭梯度。兼容层将 `fill_value` 映射到原生 [`jittor.full_like`](full-like.md) 的 `val` 参数。

若 `x` 是整数张量，填入 `0.5` 时应显式指定浮点 `dtype`，以免小数部分在转换时丢失。若希望由填充值推断类型，可写 [`torch.full(x.shape, 0.5, device=x.device)`](torch-full.md)。

## 示例：给每条记录分配相同权重

整数编号与权重共用形状。把权重设为四分之一，四条记录的总权重为 1。

```python
from jittor.compat.shim import activate
activate()
import torch

ids = torch.tensor([6, 2, 1, 7], dtype=torch.int64, device="cpu")
weights = torch.full_like(ids, fill_value=0.25, dtype=torch.float32)
assert weights.sync().location() == "cpu" and tuple(weights.shape) == (4,)
assert weights.dtype == torch.float32 and weights.sum().item() == 1.
assert weights.tolist() == [0.25, 0.25, 0.25, 0.25]
assert ids.tolist() == [6, 2, 1, 7]
print(weights.tolist())
```

```text
[0.25, 0.25, 0.25, 0.25]
```
