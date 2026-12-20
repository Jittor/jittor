# torch.Tensor.argmin

`torch.Tensor.argmin(input, dim=None, keepdim=False, keepdims=None, axis=None)`

<!-- implementation -->

Return the position of the smallest entry, for example the nearest reference point in each column of a distance matrix. The method `x.argmin(dim=d)` shares its implementation with [`torch.argmin(x, dim=d)`](torch-argmin.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Supplied automatically by the calling tensor `x`. Pass it explicitly when calling `torch.Tensor.argmin(x)`. |
| `dim` | int or None | `None` | Flatten all entries by default. A single axis gives local positions along that axis. Negative indices count from the end. |
| `keepdim` | bool | `False` | Retain the reduced axis with size one. If `dim` is omitted, keep every dimension of a nonscalar input with size one. |
| `keepdims` | bool or None | `None` | Overrides `keepdim` when non-`None`. |
| `axis` | int or None | `None` | Overrides `dim` when non-`None`. |

## Returns and shapes

Returns zero-based `torch.int64` indices. Native [`jittor.argmin`](argmin.en.md) returns `(indices, values)`. This method gives only indices. For the minimum values as well, call [`x.min(dim=d)`](torch-tensor-min.en.md) and unpack `(values, indices)` in that order. There is no `out` option here.

For shape `(R, C)`, `dim=0` returns a row index per column with shape `(C,)`. Using `dim=1` returns a column index per row with shape `(R,)`. A global reduction gives a flat index i. Use `divmod(i, C)` to recover the row and column. A scalar input with axis 0 or -1 gives scalar index zero.

On CPU, tied finite minimum values select the first occurrence. Invalid axes and empty reduction axes raise `IndexError`.

## Example comparing column indices and flat indices

Choose a reference point per column. The shortest distance overall is at row 1 and column 1, with flat index 4.

```python
from jittor.compat.shim import activate
activate()
import torch

dist = torch.tensor([[2., 6., 8.], [4., 1., 3.]], device="cpu")
rows = dist.argmin(dim=0)
assert rows.sync().location() == "cpu" and rows.dtype == torch.int64
assert tuple(rows.shape) == (3,) and rows.tolist() == [0, 1, 1]
position = dist.argmin().item()
assert position == 4 and divmod(position, 3) == (1, 1)
print(rows.tolist(), position)
```

```text
[0, 1, 1] 4
```
