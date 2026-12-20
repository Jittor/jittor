# torch.index_select

`torch.index_select(input, dim, index, *, out=None)`

<!-- implementation -->

Select complete slices along one axis using a shared index sequence. Use this to extract columns, reorder samples or repeat records. For a different column sequence in each row, see [`gather`](torch-gather.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Source tensor. The default result retains its dtype. |
| `dim` | int | Required | Selected axis. Negative values count from the end. There is no `axis` alias. |
| `index` | Integer Tensor | Required | A vector or a single scalar index. Prefer `torch.int64` on the input device. Use zero-based positions below the selected axis length. |
| `out` | Tensor or None | `None` | Keyword only. Write to and return this tensor. For a shape mismatch the result is cast to the buffer dtype before reassignment. Match the input device and dtype. |

## Returns and shapes

For nonscalar inputs, the result retains the input rank. The selected axis changes to length `index.numel()` and other sizes stay unchanged. Order and duplicates are preserved. For example, selecting K positions on axis 1 of `(B, T, D)` gives `(B, K, D)`.

The compatibility argument is named `index`, while native [`jittor.index_select`](index-select.en.md) uses `indices`. The compatibility layer also turns a scalar index into a length-one vector, retaining the column axis for a single column. Indices with more than one dimension raise `IndexError`. For a scalar input, use axis 0 or -1 with the single index 0. The result remains scalar. There is no separate `dtype` option.

## Example selecting entire columns in a chosen order

Select the last, first and last columns for both rows. Use a scalar index separately to check the single-column shape.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 2., 3.], [4., 5., 6.]], device="cpu")
idx = torch.tensor([2, 0, 2], dtype=torch.int64, device="cpu")
y = torch.index_select(x, dim=-1, index=idx)
assert y.sync().location() == "cpu" and tuple(y.shape) == (2, 3)
assert y.tolist() == [[3., 1., 3.], [6., 4., 6.]]
single = torch.index_select(x, 1, torch.tensor(1, dtype=torch.int64, device="cpu"))
assert tuple(single.shape) == (2, 1) and single.tolist() == [[2.], [5.]]
print(y.tolist())
```

```text
[[3.0, 1.0, 3.0], [6.0, 4.0, 6.0]]
```
