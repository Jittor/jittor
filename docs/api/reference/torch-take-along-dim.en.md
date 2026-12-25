# torch.take_along_dim

`torch.take_along_dim(input, indices, dim=None)`

<!-- implementation -->

Retrieve elements at positions supplied by an index tensor. When an axis is specified, the compatibility layer first broadcasts the data and indices on the other axes, then calls [`gather`](torch-gather.en.md). This lets several samples share a row of indices.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Source of the selected values. |
| `indices` | Integer Tensor | Required | Zero-based positions along the chosen axis. Prefer `torch.int64` on the input device. Repeats are allowed. The keyword is `indices`. |
| `dim` | int or None | `None` | Omit to flatten both the input and indices first. Negative axes are supported. An explicit axis requires a nonscalar input. |

## Returns and indexing rules

The result retains the input dtype. There are no `out`, `axis` or `dtype` options here.

- With `dim=None`, returns a vector of length `indices.numel()`. Indices refer to `[0, input.numel())`. Even a matrix of indices produces a flat result.
- With an explicit `dim`, input and indices must have the same rank. The output size on that axis is `indices.shape[dim]` and each index must be below `input.shape[dim]`. Other dimensions must match or have size one on one side. Incompatible sizes raise `RuntimeError`.
- The implementation normalizes axes with `dim % input.ndim`. Use a valid axis because out-of-range numbers can wrap to a different axis.

Given the `indices` field from [`topk`](torch-topk.en.md), selecting on the same axis recovers its `values` field.

## Example sharing indices across rows

Indices of shape `(1, 2)` broadcast across two rows, selecting the last and first columns. Omitting the axis uses those indices near the beginning of the flattened input.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[10., 20., 30.], [40., 50., 60.]], device="cpu")
idx = torch.tensor([[2, 0]], dtype=torch.int64, device="cpu")
columns = torch.take_along_dim(x, idx, dim=1)
flat = torch.take_along_dim(x, idx)
assert columns.sync().location() == "cpu" and tuple(columns.shape) == (2, 2)
assert columns.tolist() == [[30., 10.], [60., 40.]]
assert tuple(flat.shape) == (2,) and flat.tolist() == [30., 10.]
print(columns.tolist(), flat.tolist())
```

```text
[[30.0, 10.0], [60.0, 40.0]] [30.0, 10.0]
```
