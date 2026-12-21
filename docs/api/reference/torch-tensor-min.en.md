# torch.Tensor.min

`torch.Tensor.min(input, *args, **kwargs)`

<!-- implementation -->

Find the minimum of a collection of values. Select the lowest cost and column index in each row, or use elementwise comparison to cap the data. This method shares its implementation with [`torch.min`](torch-min.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Supplied automatically by `x` in `x.min()`. Pass it explicitly for `torch.Tensor.min(x)`. |
| `*args` | Positional arguments | None supplied | Omit for a global reduction. Supply an integer dimension and optional retention flag, or a second tensor for elementwise comparison. |
| `**kwargs` | Keyword arguments | None supplied | Accepts the options below. Keep the reduction and elementwise forms separate. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `dim` | int or None | `None` | A single axis, possibly negative. The alias `axis` applies when `dim` is absent. |
| `keepdim` | bool | `False` | Keep the selected axis with size one. Has no effect on a global reduction. |
| `other` | Tensor or None | `None` | Second tensor broadcastable with `x`. Select the smaller entry per position. An integer positional argument denotes an axis. |

## Returns and overloads

- `x.min()` returns a scalar tensor holding the global minimum.
- `x.min(dim=d)` returns a named tuple `(values, indices)`. The `values` field gives each group's minimum. The `indices` field contains zero-based `torch.int64` positions along the chosen axis. Both have the same shape, dropping the reduced axis by default. For indices alone, see [`argmin`](torch-tensor-argmin.en.md).
- `x.min(other)` returns one tensor with the broadcast shape of the operands.

The spellings `keepdims` and `keepdim` have different return conventions here. Passing `keepdims` with a final `s` selects native Jittor reduction and returns values alone. Use `keepdim` for both values and indices. Ordinary calls leave an `out` buffer unchanged.

## Example selecting the least expensive option

Each row holds costs for three options. Retrieve the minimum cost and corresponding option per row, then cap the costs with an elementwise comparison.

```python
from jittor.compat.shim import activate
activate()
import torch

cost = torch.tensor([[4., 2., 9.], [1., 6., 3.]], device="cpu")
best, choice = cost.min(dim=1)
assert best.sync().location() == "cpu" and tuple(best.shape) == (2,)
assert best.tolist() == [2., 1.] and choice.tolist() == [1, 0]
limit = torch.tensor([5., 5., 5.], device="cpu")
assert cost.min(limit).tolist() == [[4., 2., 5.], [1., 5., 3.]]
print(best.tolist(), choice.tolist())
```

```text
[2.0, 1.0] [1, 0]
```
