# torch.nanmean

`torch.nanmean(input, dim=None, keepdim=False, **kwargs)`

<!-- implementation -->

忽略 `NaN` 计算算术平均值。每组只把非 `NaN` 元素计入总和及分母。零是有效观测值。所有值都应参与计算时可用 [`mean`](torch-mean.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 建议使用实浮点张量。若数据是整数，请先转换为浮点类型或传入浮点 `dtype`。 |
| `dim` | int、整数序列或 None | `None` | 默认归约全部元素。也可以指定单轴、负轴号或多个轴。 |
| `keepdim` | bool | `False` | 设为 `True` 时保留归约轴，长度变为 1。 |
| `**kwargs` | 关键字参数 | 无 | 当前实现读取下表中的 `dtype`，不处理 `out`。请使用返回的张量。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `dtype` | torch.dtype 或 None | `None` | 指定结果类型，默认沿用输入类型。结果类型为 `float16` 或 `bfloat16` 时，先用 `float32` 计算，再转回目标类型。 |

## 返回值与形状

返回每组非 `NaN` 元素的均值。输入形状为 `(B, T)` 时，沿 `dim=1` 得到 `(B,)`，保留维度时为 `(B, 1)`。默认全局归约得到零维张量。

浮点组中若所有元素都是 `NaN`，有效项计数为零，结果也是 `NaN`。正负无穷不会被过滤。若同一组同时含有正负无穷，求和也会产生 `NaN`。

## 示例

第一行按 `(1 + 5) / 2` 计算。第二行的零参与平均，结果是 `(0 + 4 + 8) / 3`。第三行没有有效观测值。

```python
from jittor.compat.shim import activate
activate()
import torch

import math

nan = float("nan")
x = torch.tensor([[1., nan, 5.], [0., 4., 8.], [nan, nan, nan]], device="cpu")
avg = torch.nanmean(x, dim=1, dtype=torch.float64)
assert avg.sync().location() == "cpu" and avg.dtype == torch.float64
assert tuple(avg.shape) == (3,)
values = avg.tolist()
assert values[:2] == [3.0, 4.0] and math.isnan(values[2])
print(values)
```

```text
[3.0, 4.0, nan]
```
