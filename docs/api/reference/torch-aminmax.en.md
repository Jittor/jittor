# torch.aminmax

`torch.aminmax(input, dim=None, keepdim=False, *, out=None)`

<!-- implementation -->

Get the minimum and maximum together. Use the pair to inspect the range of a batch of observations or check lower and upper bounds per feature.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `input` | Tensor | required | Real-valued input. Reduced axes must be nonempty. |
| `dim` | int or None | `None` | Typically one axis to reduce. Defaults to all elements. |
| `keepdim` | bool | `False` | Keep each reduced axis at length one. A full reduction can retain all original axes. |
| `out` | pair of tensors or None | `None` | Keyword-only. Supply destination buffers for the minimum and maximum, in that order. |

## Return values and buffers

Unpack the named tuple with `low, high = torch.aminmax(x)` or read `result.min` and `result.max`. Both entries contain values and have the same shape. Reducing axis 1 of a `(B, C)` tensor gives two tensors of shape `(B,)` or `(B, 1)` when keeping the axis. To get locations as well, call the single-axis forms of [torch.min](torch-min.en.md) and [torch.max](torch-max.en.md) separately.

The current compatibility layer computes the two extrema separately. Both `out` buffers must match the input device and the result dtype. If a shape differs, the implementation attempts to resize that buffer before writing the result. Supply two independent, writable tensors.

## Example

Get bounds for each row and subtract the minimum from the maximum to obtain the range. Check that both result fields refer to the supplied buffers.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[2., -1., 4.], [9., 3., 7.]], device="cpu")
low = torch.empty((2, 1), dtype=x.dtype, device="cpu")
high = torch.empty((2, 1), dtype=x.dtype, device="cpu")
bounds = torch.aminmax(x, dim=1, keepdim=True, out=(low, high))
assert bounds.min is low and bounds.max is high
assert low.sync().location() == high.sync().location() == "cpu"
assert tuple(low.shape) == tuple(high.shape) == (2, 1)
assert low.tolist() == [[-1.], [3.]] and high.tolist() == [[4.], [9.]]
assert (high - low).tolist() == [[5.], [6.]]
print(low.tolist(), high.tolist())
```
