# torch.Tensor.max

`torch.Tensor.max(input, *args, **kwargs)`

<!-- implementation -->

Find the maximum of a collection of values. Select peak observations and their row indices by column, or compare elementwise with another tensor. This method shares its implementation with [`torch.max`](torch-max.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Supplied automatically by `x` in `x.max()`. Pass it explicitly for `torch.Tensor.max(x)`. |
| `*args` | Positional arguments | None supplied | Omit for a global reduction. Supply an integer dimension and optional retention flag, or a second tensor for elementwise comparison. |
| `**kwargs` | Keyword arguments | None supplied | Accepts the options below. Keep the reduction and elementwise forms separate. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `dim` | int or None | `None` | A single axis, possibly negative. The alias `axis` applies when `dim` is absent. |
| `keepdim` | bool | `False` | Keep the selected axis with size one. Has no effect on a global reduction. |
| `other` | Tensor or None | `None` | Second tensor broadcastable with `x`. Select the larger entry per position. An integer positional argument denotes an axis. |

## Returns and overloads

- `x.max()` returns a scalar tensor holding the global maximum.
- `x.max(dim=d)` returns a named tuple `(values, indices)`. The `values` field gives each group's maximum. The `indices` field contains zero-based `torch.int64` positions along the chosen axis. Both have the same shape, dropping the reduced axis by default. For indices alone, see [`argmax`](torch-tensor-argmax.en.md).
- `x.max(other)` returns one tensor with the broadcast shape of the operands.

The spellings `keepdims` and `keepdim` have different return conventions here. Passing `keepdims` with a final `s` selects native Jittor reduction and returns values alone. Use `keepdim` for both values and indices. Ordinary calls leave an `out` buffer unchanged.

## Example finding peak observations in each column

Each row represents a time point. Retaining the time axis gives a row of maxima and a row of corresponding indices.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[4., 8.], [9., 2.], [7., 5.]], device="cpu")
peaks = x.max(dim=0, keepdim=True)
assert peaks.values.sync().location() == "cpu"
assert tuple(peaks.values.shape) == tuple(peaks.indices.shape) == (1, 2)
assert peaks.values.tolist() == [[9., 8.]]
assert peaks.indices.dtype == torch.int64 and peaks.indices.tolist() == [[1, 0]]
assert x.max().item() == 9.
print(peaks.values.tolist(), peaks.indices.tolist())
```

```text
[[9.0, 8.0]] [[1, 0]]
```
