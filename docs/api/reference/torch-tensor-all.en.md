# torch.Tensor.all

`torch.Tensor.all(*a, **k)`

<!-- implementation -->

Check whether every entry in each slice is true, for example whether all features of a sample pass a test. The call `x.all()` receives `x` as `self` automatically and performs a logical AND over the whole tensor by default.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*a` | Positional arguments | None supplied | Pass `dim` followed by `keepdim`, as in `x.all(1, True)`. |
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

One zero makes the group false. To check for at least one nonzero entry, see [`x.any()`](torch-tensor-any.en.md). Negative numbers and `NaN` count as true. The result usually has dtype `torch.bool`. An input of dtype `torch.uint8` gives `torch.uint8` output containing zeros and ones.

For an input of shape `(N, T, D)`, `dim=(1, 2)` gives `(N,)`, or `(N, 1, 1)` with `keepdim=True`. Repeated axes raise `RuntimeError` and invalid axes raise `IndexError`. For an output buffer, use the top-level [`torch.all`](torch-all.en.md) with `dim` for axis selection.

## Example validating each row

Check each element for positivity, then require the whole row to pass.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 3.], [2., 0.], [4., 8.]], device="cpu")
positive = x > 0
complete = positive.all(dim=1)
assert complete.sync().location() == "cpu" and complete.dtype == torch.bool
assert tuple(complete.shape) == (3,) and complete.tolist() == [True, False, True]
assert not positive.all().item()
print(complete.tolist())
```

```text
[True, False, True]
```
