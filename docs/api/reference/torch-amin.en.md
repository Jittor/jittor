# torch.amin

`torch.amin(input, dim=None, keepdim=False, keepdims=None, axis=None)`

<!-- implementation -->

Find minima over one or more axes. For a batch of distance matrices of shape `(B, M, N)`, reducing the last two axes gives the distance of the closest pair in each sample.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `input` | Tensor | required | Real-valued tensor to compare. Every reduced axis must be nonempty. |
| `dim` | int, tuple of ints or None | `None` | One axis or several axes to reduce together. Negative indices are valid. Defaults to all elements. |
| `keepdim` | bool | `False` | Retain each reduced axis with length one for broadcasting against the input. |
| `keepdims` | bool or None | `None` | Compatibility spelling. A Boolean value overrides `keepdim`. |
| `axis` | int, tuple of ints or None | `None` | Compatibility alias. A non-None value overrides `dim`. |

## Return value and shape

Returns one `torch.Tensor` containing the minimum values. By default, reduced axes disappear and a full reduction produces a scalar tensor of shape `()`. Keeping the axes preserves input rank.

To get indices along one axis as well, pass `dim` to [torch.min](torch-min.en.md) and unpack `values, indices` in that order. `torch.amin` supports multiple reduction axes. It accepts neither a second tensor for elementwise comparison nor an `out` buffer. For floating-point inputs, backward splits the gradient equally among positions tied for the minimum.

## Example

Take a minimum per distance matrix. Retaining both axes gives shape `(2, 1, 1)`, so each matrix can subtract its own minimum directly.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[[5., 2.], [3., 7.]], [[8., 6.], [4., 9.]]], device="cpu")
low = torch.amin(x, dim=(1, 2), keepdim=True)
assert low.sync().location() == "cpu" and tuple(low.shape) == (2, 1, 1)
assert low.tolist() == [[[2.]], [[4.]]]
assert (x - low).tolist() == [[[3., 0.], [1., 5.]], [[4., 2.], [0., 5.]]]
print(low.tolist())
```
