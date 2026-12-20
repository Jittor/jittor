# torch.where

`torch.where(condition, input=None, other=None, *, out=None)`

<!-- implementation -->

Select elements from two sources according to a condition. Given only a condition tensor, return the coordinates of matching entries. Both forms can use the same boolean mask.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `condition` | Tensor | Required | Prefer a boolean tensor. True entries select `input` and false entries select `other`. |
| `input` | Tensor, scalar or None | `None` | Values for true positions. If omitted, also omit `other`. |
| `other` | Tensor, scalar or None | `None` | Values for false positions. Providing only one branch raises `TypeError`. |
| `out` | Tensor or None | `None` | Keyword only. The current compatibility layer accepts this argument but leaves the supplied tensor unchanged. Use the return value. |

## Two calling forms

- `torch.where(condition)` returns a tuple of index tensors. For a two-dimensional mask, unpack `rows, cols`. Match i is at `(rows[i], cols[i])`. Each vector has length equal to the number of true entries.
- `torch.where(condition, input, other)` returns a single tensor with the common broadcast shape of all three arguments. A condition of shape `(N, 1)` can select entire rows of an `(N, D)` result. Incompatible shapes raise `RuntimeError`.

Native [`jittor.where`](where.en.md) accepts an explicit coordinate dtype. The compatibility interface has no `dtype` argument and defaults to `torch.int64` coordinates. Prefer matching dtypes and devices for tensor branches. With a floating-point tensor on one branch and a Python real number on the other, the compatibility layer converts the scalar to the tensor dtype. To replace masked entries with a fixed value, see [`masked_fill`](torch-masked-fill.en.md).

## Example locating and replacing negative entries

Collect the row and column coordinates of negative values and then zero those positions.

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
