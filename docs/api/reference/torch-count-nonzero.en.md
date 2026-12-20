# torch.count_nonzero

`torch.count_nonzero(input, dim=None)`

<!-- implementation -->

Count elements that differ from zero. For a valid-position mask of shape `(B, T)`, counting along the time axis gives the valid length of each sample.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `input` | Tensor | required | Count `True` entries in Boolean tensors and entries satisfying `input != 0` in numeric tensors. |
| `dim` | int, tuple of ints or None | `None` | One or more reduction axes. Negative indices are accepted. Defaults to the whole tensor. |

## Return value and counting rules

Returns a tensor of integer counts. The default result is a scalar tensor of shape `()`. Specified axes are removed. For example, reducing `(B, H, W)` over `(1, 2)` gives `(B,)`. The current interface has no `keepdim` or `out` parameter. To restore a single reduced axis, call `unsqueeze(dim)` on the result.

Positive values, negative values and NaN all count. To ignore small floating-point noise, create a threshold mask first, for example `torch.count_nonzero(x.abs() > 1e-5)`. For a simple existence test, use [torch.any](torch-any.en.md). For extrema and their positions along one axis, use [torch.min](torch-min.en.md) or [torch.max](torch-max.en.md).

## Example

The positive and negative values in row two sum to zero, but there are two nonzero entries. Count each row and check the total.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[0., 3., 0.], [2., 0., -2.], [0., 0., 0.]], device="cpu")
counts = torch.count_nonzero(x, dim=1)
total = torch.count_nonzero(x)
assert counts.sync().location() == total.sync().location() == "cpu"
assert tuple(counts.shape) == (3,) and counts.tolist() == [1, 2, 0]
assert tuple(total.shape) == () and total.item() == 3
print(counts.tolist(), total.item())
```
