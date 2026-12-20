# torch.any

`torch.any(input, dim=None, keepdim=False, *, axis=None, keepdims=None, out=None)`

<!-- implementation -->

Test whether at least one element in a group is true, for example whether a record contains an anomaly. To require every element to be true, use [`all`](torch-all.en.md).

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

A single nonzero value makes the result true for that slice. With `out` omitted, results usually have dtype `torch.bool`. Input of dtype `torch.uint8` retains that byte dtype with values 0 or 1. To test for missing values, first build a mask with `torch.isnan(x)` and reduce that mask.

For shape `(B, H, W)`, `dim=(1, 2)` gives `(B,)` or `(B, 1, 1)` with `keepdim=True`. Omitting the axes gives a scalar tensor by default. Explicit `dim=()` preserves the input shape. Native `jittor.any` interprets the empty tuple as all axes.

Negative axes are supported. An out-of-range axis raises `IndexError`. Repeating an axis, as in `(1, -1)` for a two-dimensional input, raises `RuntimeError`.

## Example finding flagged samples

Each sample has a two-by-two grid of flags. Reduce both axes in one call to obtain one flag per sample.

```python
from jittor.compat.shim import activate
activate()
import torch

flags = torch.tensor([[[0, 0], [0, 0]], [[0, 2], [0, 0]]],
                     dtype=torch.uint8, device="cpu")
marked = torch.any(flags, dim=(1, 2))
assert marked.sync().location() == "cpu" and marked.dtype == torch.uint8
assert tuple(marked.shape) == (2,) and marked.tolist() == [0, 1]
assert torch.any(flags).item() == 1
print(marked.tolist())
```

```text
[0, 1]
```
