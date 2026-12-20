# torch.Tensor.any

`torch.Tensor.any(*a, **k)`

<!-- implementation -->

Check whether each slice contains a true entry, for example to find records containing at least one error. The call `x.any()` receives `x` as `self` automatically and performs a logical OR over the whole tensor by default.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*a` | Positional arguments | None supplied | Pass `dim` followed by `keepdim`, as in `x.any(1, True)`. |
| `**k` | Keyword arguments | None supplied | Use the axis and shape options below. The method rejects `out` and `dtype`. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `dim` | int, sequence of ints or None | `None` | Select all axes by default. Accepts negative indices and multiple distinct axes. An empty tuple `()` only converts entries to truth values without reducing. |
| `keepdim` | bool | `False` | Retain each selected dimension with size one. |
| `axis` | int, sequence of ints or None | `None` | Keyword only. Overrides `dim` and `dims` when non-`None`. |
| `dims` | int, sequence of ints or None | `None` | Method-specific keyword alias. Overrides `dim` when non-`None`. |
| `keepdims` | bool or None | `None` | Keyword only. Overrides `keepdim` when non-`None`. |

## Returns and truth conversion

One nonzero entry makes the group true. To require all entries to be nonzero, see [`x.all()`](torch-tensor-all.en.md). Negative numbers and `NaN` count as true. The result usually has dtype `torch.bool`. An input of dtype `torch.uint8` gives `torch.uint8` output containing zeros and ones.

For an input of shape `(N, T, D)`, `dim=(1, 2)` gives `(N,)`, or `(N, 1, 1)` with `keepdim=True`. Repeated axes raise `RuntimeError` and invalid axes raise `IndexError`. For an output buffer, use the top-level [`torch.any`](torch-any.en.md) with `dim` for axis selection.

## Example finding negative entries by sample

Check for negative values over each sample’s final two axes and keep them for subsequent broadcasting.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[[1., 0.], [2., 3.]], [[1., -4.], [0., 5.]]], device="cpu")
negative = (x < 0).any(dims=(1, 2), keepdim=True)
assert negative.sync().location() == "cpu" and negative.dtype == torch.bool
assert tuple(negative.shape) == (2, 1, 1)
assert negative.tolist() == [[[False]], [[True]]]
print(negative.tolist())
```

```text
[[[False]], [[True]]]
```
