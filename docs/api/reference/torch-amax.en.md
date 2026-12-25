# torch.amax

`torch.amax(input, dim=None, keepdim=False, keepdims=None, axis=None)`

<!-- implementation -->

Find maxima over one or more axes. For scores of shape `(B, T, C)`, reducing the batch and time axes together finds the highest score for each class.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `input` | Tensor | required | Real-valued tensor to compare. Every reduced axis must be nonempty. |
| `dim` | int, tuple of ints or None | `None` | One axis or several axes to reduce together. Negative indices are valid. Defaults to all elements. |
| `keepdim` | bool | `False` | Retain each reduced axis with length one for broadcasting against the input. |
| `keepdims` | bool or None | `None` | Compatibility spelling. A Boolean value overrides `keepdim`. |
| `axis` | int, tuple of ints or None | `None` | Compatibility alias. A non-None value overrides `dim`. |

## Return value and shape

Returns one `torch.Tensor` containing the maximum values. By default, reduced axes disappear and a full reduction produces a scalar tensor of shape `()`. Keeping the axes preserves input rank.

To get indices along one axis as well, pass `dim` to [torch.max](torch-max.en.md) and unpack `values, indices` in that order. `torch.amax` supports multiple reduction axes. It accepts neither a second tensor for elementwise comparison nor an `out` buffer. For floating-point inputs, backward splits the gradient equally among positions tied for the maximum.

## Example

Reduce nonadjacent axes 0 and 2 to keep only the time axis. Then omit the axes to find the highest score in the entire batch.

```python
from jittor.compat.shim import activate
activate()
import torch

scores = torch.tensor([[[1., 4.], [3., 2.]], [[6., 5.], [8., 7.]]], device="cpu")
peaks = torch.amax(scores, dim=(0, 2))
highest = torch.amax(scores)
assert peaks.sync().location() == "cpu"
assert tuple(peaks.shape) == (2,) and peaks.tolist() == [6., 8.]
assert tuple(highest.shape) == () and highest.item() == 8.
print(peaks.tolist(), highest.item())
```
