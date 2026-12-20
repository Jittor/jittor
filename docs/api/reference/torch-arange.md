# torch.arange

`torch.arange(*args, **kwargs)`

<!-- implementation -->

按步长生成一维等差序列。起点计入序列，终点排除在外。若需要固定点数并包含两个端点，请用 [`linspace`](torch-linspace.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 可写 `arange(end)`、`arange(start, end)` 或 `arange(start, end, step)`。 |
| `**kwargs` | 关键字参数 | 无 | 可按名称传入边界、步长与下表中的构造选项。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `start` | 数值或标量 Tensor | `0` | 起点。只有一个位置参数时，它表示终点，起点为 0。 |
| `end` | 数值或标量 Tensor | 必填 | 不包含在结果中的终点。 |
| `step` | 数值或标量 Tensor | `1` | 步长不能为零。递增序列用正数，递减序列用负数。 |
| `dtype` | torch.dtype 或 None | `None` | 整数边界和整数步长默认产生 `torch.int64`。任一参数为浮点数时使用 `torch.get_default_dtype()`。显式传 `None` 也会推断类型。 |
| `device` | str、torch.device 或 None | `None` | 显式指定的设备优先。否则前两个位置参数中的第一个张量决定使用 CPU 还是 CUDA。传入 Python 数值时沿用前端默认设备。 |
| `requires_grad` | bool | `False` | 设为 `True` 创建记录梯度的新叶子张量，结果须为浮点或复数类型。 |
| `pin_memory` | bool | `False` | 为非空 CPU 张量请求页锁定内存。仅使用 CPU 时可能只设置兼容标记，未实际锁定内存。 |

当前兼容层忽略 `out`、`layout`、`memory_format`、`non_blocking`。传入 `out` 不会写入指定缓冲区。

## 返回值与边界

返回新的一维张量。步长方向正确时，第 `i` 个值为 `start + i * step`，数学上的长度为 `ceil((end-start)/step)`。起止相同时得到空张量。方向相反时各执行路径的处理可能不同，调用前请确认步长符号。

浮点步长可能产生舍入误差，特别是在接近终点时。要求固定长度的索引应先用整数构造。原生 [`jittor.arange`](arange.md) 对标量张量参数会读取标量值，结果与边界或步长没有求导关系。

## 示例：按降序生成索引并计算采样时间

第一个序列按 2 递减，不含终点 1。第二个序列使用四分之一秒的步长，终点 1 秒同样不计入。

```python
from jittor.compat.shim import activate
activate()
import torch

indices = torch.arange(7, 1, -2, device="cpu")
times = torch.arange(0, 1, 0.25, device="cpu")
assert indices.sync().location() == times.sync().location() == "cpu"
assert indices.dtype == torch.int64 and indices.tolist() == [7, 5, 3]
assert times.dtype == torch.get_default_dtype()
assert times.tolist() == [0., 0.25, 0.5, 0.75]
print(indices.tolist(), times.tolist())
```

```text
[7, 5, 3] [0.0, 0.25, 0.5, 0.75]
```
