# torch.Tensor.reshape

`torch.Tensor.reshape(*shape)`

<!-- implementation -->

Regroup elements in their current logical order. For example, reshape features from `(B, T, H)` to `(B*T, H)` with `x.reshape(-1, H)`. Each row still contains the features for one time step.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `*shape` | integers or a sequence of integers | required | Target shape, as in `x.reshape(2, 3)` or `x.reshape((2, 3))`. Use at most one `-1` for an inferred dimension. |

## Return value and storage

Returns a `torch.Tensor` with the same element count, dtype and device. For a nonempty input, the product of the known sizes must divide the element count exactly to infer `-1`. Six elements cannot form a tensor of shape `(4, -1)`.

The compatibility layer tries a view with compatible strides first. If the shape cannot use the existing layout, it copies the values into contiguous storage in logical index order. Use [view](torch-tensor-view.en.md) when storage sharing is required and handle incompatible strides. Use `clone()` for independent edits.

## Example

Flatten a matrix directly, then flatten its transpose. Both results have six elements. The second reads down the original columns and requires new storage.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1, 2, 3], [4, 5, 6]], device="cpu")
rows = x.reshape(-1)
cols = x.transpose(0, 1).reshape(-1)
assert tuple(rows.shape) == tuple(cols.shape) == (6,)
assert rows.tolist() == [1, 2, 3, 4, 5, 6]
assert cols.tolist() == [1, 4, 2, 5, 3, 6]
assert rows.data_ptr() == x.data_ptr()
assert cols.data_ptr() != x.data_ptr()
print(rows.tolist(), cols.tolist())
```
