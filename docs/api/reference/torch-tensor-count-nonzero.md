# torch.Tensor.count_nonzero

`torch.Tensor.count_nonzero(input, dim=None)`

<!-- implementation -->

统计非零元素的个数。可以按样本计算有效位置数，或对比较产生的布尔掩码计数。`x.count_nonzero(dim=1)` 与顶层 [`torch.count_nonzero(x, dim=1)`](torch-count-nonzero.md) 共用实现。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 数值张量或布尔张量。调用 `x.count_nonzero()` 时由 `x` 自动传入。通过类调用 `torch.Tensor.count_nonzero(x)` 时需显式传入。 |
| `dim` | int、整数序列或 None | `None` | 默认统计整个输入。可指定单个轴或选取多个不同的轴，支持负轴号。 |

## 返回值与判定规则

返回整数计数张量，默认全局计数为标量。对于形状 `(B, H, W)` 的输入，`dim=2` 得到 `(B, H)`，`dim=(1, 2)` 得到 `(B,)`。选中的轴从结果形状中移除。

- 判断条件是 `x != 0`。负数、很小的非零数和 `NaN` 都计入总数，布尔张量中只统计 `True`。若需要容差，可先构造 `x.abs() > tol` 再计数。
- 方法不提供 `keepdim`、`axis`、`dtype` 或 `out`。若要保留被统计的轴，可用 [`(x != 0).sum(dim=d, keepdim=True)`](torch-tensor-sum.md)。
- 若只需要判断是否存在非零项，可用 [`any`](torch-tensor-any.md)。

## 示例：统计每张图中的非零像素

每张图包含两行两列。沿两个空间轴一起计数，再将所有样本的计数与全局结果对照。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[[1., 0.], [0., -2.]], [[3., 4.], [0., 5.]]], device="cpu")
counts = x.count_nonzero(dim=(1, 2))
assert counts.sync().location() == "cpu" and tuple(counts.shape) == (2,)
assert counts.tolist() == [2, 3]
assert x.count_nonzero().item() == counts.sum().item() == 5
print(counts.tolist())
```

```text
[2, 3]
```
