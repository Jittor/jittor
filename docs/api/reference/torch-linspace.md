# torch.linspace

`torch.linspace(*args, **kwargs)`

<!-- implementation -->

在两个端点之间均匀取指定数量的点。适合生成插值系数、采样网格或逐渐降低的参数序列。若需要指定步长并排除终点，请用 [`arange`](torch-arange.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 按 `start`、`end`、`steps` 的顺序传入。标量张量作为起止位置参数时会转换为 Python 浮点数。 |
| `**kwargs` | 关键字参数 | 无 | 可按下表名称指定端点、点数与构造选项。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `start` | 实数或标量 Tensor | 必填 | 第一个点。 |
| `end` | 实数或标量 Tensor | 必填 | 最后一个点，可小于起点。 |
| `steps` | int 或整数标量 Tensor | 必填 | 点数，不能为负。传入负数引发 `RuntimeError`。 |
| `dtype` | torch.dtype 或 None | `None` | 常规浮点序列默认采用当前浮点类型。兼容层在原生计算后做类型转换，显式指定 `torch.float64` 不能恢复中间计算损失的精度。 |
| `device` | str、torch.device 或 None | `None` | 默认使用当前默认设备。可显式指定 `"cpu"`。 |
| `requires_grad` | bool | `False` | 设为 `True` 创建记录梯度的新叶子张量，结果须为浮点或复数类型。 |
| `pin_memory` | bool | `False` | 为非空 CPU 张量请求页锁定内存。仅使用 CPU 时可能只设置兼容标记，未实际锁定内存。 |

当前兼容层忽略 `out`、`layout`、`memory_format`、`non_blocking`。传入 `out` 不会写入指定缓冲区。

## 返回值与点数

返回形状为 `(steps,)` 的张量。点数至少为 2 时，相邻点间距为 `(end-start)/(steps-1)`。原生 [`jittor.linspace`](linspace.md) 会单独写入终点，避免步长舍入导致最后一个值略过终点。

点数为 0 时返回空向量，为 1 时只返回起点。单点路径直接用起点创建张量，若起点为整数且要求浮点结果，请显式指定 `dtype`。结果是独立叶子，无法通过它向端点求导。

## 示例：从 1 均匀下降到 0

五个点分成四段，每段下降 0.25。只取一个点时仍从 1 开始。

```python
from jittor.compat.shim import activate
activate()
import torch

grid = torch.linspace(1., 0., steps=5, dtype=torch.float32, device="cpu")
first = torch.linspace(1., 0., steps=1, device="cpu")
assert grid.sync().location() == "cpu" and tuple(grid.shape) == (5,)
assert grid.tolist() == [1., 0.75, 0.5, 0.25, 0.]
assert first.tolist() == [1.]
print(grid.tolist())
```

```text
[1.0, 0.75, 0.5, 0.25, 0.0]
```
