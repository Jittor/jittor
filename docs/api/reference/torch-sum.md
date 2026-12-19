# torch.sum

`torch.sum(input, *a, **k)`

<!-- implementation -->

将张量沿指定轴相加。省略轴时得到所有元素的总和。对布尔掩码求和可以统计满足条件的位置数。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 要相加的数值或布尔张量。 |
| `*a` | 位置参数 | 无 | 通常依次为 `dim` 和 `keepdim`，例如 `torch.sum(x, 1, True)`。 |
| `**k` | 关键字参数 | 无 | 可按下表指定轴、是否保留维度、累加类型和输出张量。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `dim` | int、整数元组或 None | `None` | 默认对全部元素求和。可用负轴号、元组或列表。兼容层也接受 `axis` 和 `dims`，重复指定时优先级为 `dims`、`dim`、`axis`。 |
| `keepdim` | bool | `False` | 设为 `True` 时保留归约轴，长度变为 1。也接受 `keepdims`，两者都传时以 `keepdim` 为准。 |
| `dtype` | torch.dtype 或 None | `None` | 先将输入转成指定类型再求和。指定较窄的整型可能导致溢出。 |
| `out` | Tensor 或 None | `None` | 写入并返回提供的张量。省略 `dtype` 时使用 `out.dtype`。显式类型与 `out.dtype` 不同会引发 `RuntimeError`。 |

## 返回值与类型

返回包含各组总和的张量。对形状 `(B, T, D)` 的输入，`dim=1` 得到 `(B, D)`，`dim=(1, 2), keepdim=True` 得到 `(B, 1, 1)`。省略轴和 `keepdim` 时返回零维张量，可用 `.item()` 取值。标量输入允许使用轴 0 或 -1，结果仍是标量。

未指定 `dtype` 或 `out` 时，兼容层将布尔和常见整数输入提升为 `torch.int64` 再求和。浮点输入通常保留原类型。如需按每组元素个数归一化，请用 [`mean`](torch-mean.md)。

## 示例：统计每条记录的有效位置

先按行计数，再沿两个轴统计整批数量。保留的轴便于后续广播。

```python
from jittor.compat.shim import activate
activate()
import torch

valid = torch.tensor([[True, False, True], [False, False, True]], device="cpu")
rows = torch.sum(valid, dim=1, keepdim=True)
total = torch.sum(valid, dim=(0, 1), keepdim=True)
assert rows.sync().location() == "cpu" and rows.dtype == torch.int64
assert tuple(rows.shape) == (2, 1) and rows.tolist() == [[2], [1]]
assert tuple(total.shape) == (1, 1) and total.item() == 3
print(rows.tolist(), total.item())
```

```text
[[2], [1]] 3
```
