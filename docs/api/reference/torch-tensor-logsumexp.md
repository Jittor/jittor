# torch.Tensor.logsumexp

`torch.Tensor.logsumexp(input, dim, keepdim=False)`

<!-- implementation -->

在对数域里对一组权重求和。给定对数权重 `x`，计算 `log(sum(exp(x)))`。常用于计算归一化常数。方法与顶层 [`torch.logsumexp`](torch-logsumexp.md) 采用相同的轴和类型规则。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 调用 `x.logsumexp(dim)` 时由 `x` 自动传入。通过类调用 `torch.Tensor.logsumexp(x, dim)` 时显式传入。建议使用实浮点张量。 |
| `dim` | int 或整数序列 | 必填 | 指定一个或多个轴，支持负轴号。非标量输入的空元组 `()` 表示归约全部轴。 |
| `keepdim` | bool | `False` | 默认删除归约轴。设为 `True` 时保留为长度 1 的轴，结果可与输入广播。 |

## 返回值与数值稳定性

返回对数和张量。形状为 `(B, H, W)` 的输入使用 `dim=(1, 2)` 得到 `(B,)`，保留维度时为 `(B, 1, 1)`。归约全部轴且不保留维度时结果为标量。轴号越界会引发 `IndexError`，重复指定同一轴会引发 `RuntimeError`。

对于有限输入，设组内最大值为 m。先减去 m，使指数运算的最大输入为 0，再通过 `m + log(sum(exp(x - m)))` 恢复结果。这样即使直接取指数会溢出，仍可得到有限的对数和。整组为负无穷时，结果为负无穷。

布尔和整数输入先转为当前默认浮点类型。`float16` 和 `bfloat16` 输入的结果会保留相应类型。方法不接受 `dtype` 或 `out`。希望以更高精度计算时，可先对输入调用 `.double()`。

## 示例：把大分数转成归一化权重

每组有四个相等的对数权重。保留两个空间轴，减去组内对数和后再取指数，每个位置的权重都应接近 0.25。

```python
from jittor.compat.shim import activate
activate()
import torch

import math

x = torch.tensor([[[1000., 1000.], [1000., 1000.]]], dtype=torch.float64, device="cpu")
normalizer = x.logsumexp(dim=(1, 2), keepdim=True)
assert normalizer.sync().location() == "cpu" and tuple(normalizer.shape) == (1, 1, 1)
assert abs(normalizer.item() - (1000. + math.log(4.))) < 1e-8
weights = (x - normalizer).exp()
assert tuple(weights.shape) == (1, 2, 2)
assert (weights - 0.25).abs().max().item() < 1e-8
print(round(weights.sum().item(), 6))
```

```text
1.0
```
