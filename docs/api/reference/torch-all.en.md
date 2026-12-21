# torch.all

`torch.all(input, dim=None, keepdim=False, *, axis=None, keepdims=None, out=None)`

<!-- implementation -->

Test whether every element in a group is true, for example whether every field in a record is valid. For a single true element to suffice, use [`any`](torch-any.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Boolean mask or numeric tensor. Zero is false. Nonzero entries, including negatives and `NaN`, are true. |
| `dim` | int, tuple of ints or None | `None` | Reduce all axes by default. Select one axis or several distinct axes. Lists are accepted. An empty tuple `()` performs only elementwise truth conversion. |
| `keepdim` | bool | `False` | Set to `True` to retain reduced axes with size one. |
| `axis` | int, tuple of ints or None | `None` | Keyword only. Overrides `dim` when non-`None`. |
| `keepdims` | bool or None | `None` | Keyword only. Overrides `keepdim` when non-`None`. |
| `out` | Tensor or None | `None` | Keyword only. Accepts `torch.bool` or `torch.uint8` buffers. Resizes if needed, writes and returns the same object. Other dtypes raise `RuntimeError`. |

## Returns and shapes

A single zero makes the result false for that slice. With `out` omitted, results usually have dtype `torch.bool`. Input of dtype `torch.uint8` retains that byte dtype with values 0 or 1. To test for missing values, first build a mask with `torch.isnan(x)` and reduce that mask.

For shape `(B, H, W)`, `dim=(1, 2)` gives `(B,)` or `(B, 1, 1)` with `keepdim=True`. Omitting the axes gives a scalar tensor by default. Explicit `dim=()` preserves the input shape. Native `jittor.all` interprets the empty tuple as all axes.

Negative axes are supported. An out-of-range axis raises `IndexError`. Repeating an axis, as in `(1, -1)` for a two-dimensional input, raises `RuntimeError`.

## Example checking record completeness

Zero indicates a missing field. Keep the reduced column axis for broadcasting the results back over the records.

```python
from jittor.compat.shim import activate
activate()
import torch

records = torch.tensor([[1, -2, 4], [2, 0, 5]], device="cpu")
out = torch.zeros((2, 1), dtype=torch.bool, device="cpu")
complete = torch.all(records, dim=1, keepdim=True, out=out)
assert complete is out and out.sync().location() == "cpu"
assert complete.tolist() == [[True], [False]]
assert not torch.all(records).item()
assert torch.all(records, dim=()).tolist() == [[True, True, True], [True, False, True]]
print(complete.tolist())
```

```text
[[True], [False]]
```
