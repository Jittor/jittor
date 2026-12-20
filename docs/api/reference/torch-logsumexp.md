# torch.logsumexp

`torch.logsumexp(input, dim, keepdim=False)`

<!-- implementation -->

计算指定轴上各元素的指数之和，再取自然对数。对有限输入，先减去组内最大值 `m`，用 `m + log(sum(exp(x - m)))` 计算，可避免直接对很大的正数取指数时溢出。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 通常为实浮点张量。布尔和整数输入会转为当前默认浮点类型。 |
| `dim` | int 或整数序列 | 必填 | 可用负轴号和多个不同的轴。兼容层对非标量输入将空序列解释为全部轴。 |
| `keepdim` | bool | `False` | 默认移除归约轴。设为 `True` 时保留长度为 1 的归约轴。 |

## 返回值与形状

返回对数域中的求和结果。输入形状为 `(B, T, D)` 时，`dim=(1, 2)` 得到 `(B,)`，保留维度时为 `(B, 1, 1)`。归约所有轴且不保留维度时得到标量。标量输入接受轴 0 或 −1，结果仍为标量。

轴号越界会引发 `IndexError`，重复指定同一轴会引发 `RuntimeError`。全为负无穷的一组结果为负无穷，`NaN` 会传播。此接口没有 `out` 或 `dtype` 参数。普通求和请用 [`sum`](torch-sum.md)。

## 示例

一行有两个相同的值 `a`，结果就是 `a + log(2)`。即使 `a` 为 1000，也可以直接检查这个等式。

```python
from jittor.compat.shim import activate
activate()
import torch

import math

x = torch.tensor([[1000., 1000.], [0., 0.]], dtype=torch.float64, device="cpu")
result = torch.logsumexp(x, dim=-1, keepdim=True)
assert result.sync().location() == "cpu" and tuple(result.shape) == (2, 1)
values = result.tolist()
assert math.isclose(values[0][0], 1000. + math.log(2.), abs_tol=1e-10, rel_tol=0.)
assert math.isclose(values[1][0], math.log(2.), abs_tol=1e-10, rel_tol=0.)
print([round(row[0], 5) for row in values])
```

```text
[1000.69315, 0.69315]
```
