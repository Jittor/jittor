# torch.Tensor.aminmax

`torch.Tensor.aminmax(input, dim=None, keepdim=False)`

<!-- implementation -->

Get both extrema for checking data bounds or computing a range. The compatibility layer performs separate minimum and maximum reductions, then combines the values into a named tuple.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Real-valued tensor supplied automatically by `x` in `x.aminmax()`. Pass it explicitly for `torch.Tensor.aminmax(x)`. |
| `dim` | int or None | `None` | Compare all entries by default. Supply an axis to compare each slice. Negative axes count from the end. |
| `keepdim` | bool | `False` | Retain reduced axes with size one for both outputs. A global reduction then retains every axis with size one. |

## Returns and shapes

Returns a named tuple `(min, max)`. Unpack it as `lo, hi = x.aminmax()` or access the tensors through `result.min` and `result.max`. Both fields contain values alone. To retrieve positions, use the single-axis forms of [`min`](torch-tensor-min.en.md) and [`max`](torch-tensor-max.en.md).

- For input shape `(R, C)`, `x.aminmax()` gives two scalar tensors and `dim=1` gives two vectors of length R. With `dim=0, keepdim=True` both outputs have shape `(1, C)`.
- For nonscalar inputs the current implementation also forwards axis tuples to native reductions. For explicit multi-axis selection you can also call [`amin`](torch-tensor-amin.en.md) and [`amax`](torch-tensor-amax.en.md) separately. Scalar inputs only accept explicit axis 0 or -1.
- The method has no `out` option. To populate two existing tensors use the top-level [`torch.aminmax(x, dim=d, out=(lo, hi))`](torch-aminmax.en.md). Both buffers must match the input dtype and device.

## Example computing a range per column

Each row is an observation. Reduce axis zero for both bounds and subtract them.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 7.], [4., 3.], [2., 9.]], device="cpu")
bounds = x.aminmax(dim=0, keepdim=True)
lo, hi = bounds
assert lo.sync().location() == hi.sync().location() == "cpu"
assert tuple(lo.shape) == tuple(hi.shape) == (1, 2)
assert bounds.min.tolist() == [[1., 3.]] and bounds.max.tolist() == [[4., 9.]]
assert (hi - lo).tolist() == [[3., 6.]]
print((hi - lo).tolist())
```

```text
[[3.0, 6.0]]
```
