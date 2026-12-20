# torch.where

`torch.where(condition, input=None, other=None, *, out=None)`

<!-- implementation -->

根据条件在两个来源之间逐元素选择。只传一个条件张量时，返回满足条件的位置坐标。这两种形式可以共用同一个布尔掩码。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `condition` | Tensor | 必填 | 建议使用布尔张量。为真时选取 `input`，为假时选取 `other`。 |
| `input` | Tensor、标量或 None | `None` | 条件为真时使用的值。省略时也应省略 `other`。 |
| `other` | Tensor、标量或 None | `None` | 条件为假时使用的值。只提供两个候选值中的一个会引发 `TypeError`。 |
| `out` | Tensor 或 None | `None` | 仅限关键字。兼容层当前接收此参数但不会写入指定张量。请使用返回值。 |

## 两种调用方式

- `torch.where(condition)` 返回索引张量组成的元组。对于二维掩码，解包为 `rows, cols`，第 i 个匹配位置为 `(rows[i], cols[i])`。两条向量的长度都等于真值的数量。
- `torch.where(condition, input, other)` 返回单个张量，形状为三者广播后的公共形状。比如条件形状为 `(N, 1)` 时可按整行选择 `(N, D)` 中的值。不能广播的形状会引发 `RuntimeError`。

原生 [`jittor.where`](where.md) 可显式指定坐标类型。当前兼容层没有 `dtype` 选项，默认坐标为 `torch.int64`。建议让两个张量分支的类型和设备一致。若一个分支是浮点张量而另一个是 Python 实数，兼容层按浮点张量的类型转换标量。若只需把掩码指定的位置替换成固定值，也可用 [`masked_fill`](torch-masked-fill.md)。

## 示例：查找并替换负数

先取出所有负数的行列坐标，再在这些位置填零。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., -2., 3.], [-4., 5., 6.]], device="cpu")
negative = x < 0
rows, cols = torch.where(negative)
assert rows.tolist() == [0, 1] and cols.tolist() == [1, 0]
clean = torch.where(negative, 0., x)
assert clean.sync().location() == "cpu" and tuple(clean.shape) == (2, 3)
assert clean.tolist() == [[1., 0., 3.], [0., 5., 6.]]
print(clean.tolist())
```

```text
[[1.0, 0.0, 3.0], [0.0, 5.0, 6.0]]
```
