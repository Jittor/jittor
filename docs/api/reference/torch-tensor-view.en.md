# torch.Tensor.view

`torch.Tensor.view(*shape)`

<!-- implementation -->

Access the same storage through a different shape. For instance, `x.view(B, T, heads, width)` splits a final feature dimension of size `heads*width` into a head count and a width per head.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `*shape` | integers or a sequence of integers | required | Pass sizes separately or as one shape tuple. One `-1` may be inferred from the element count. |

## Return value and strides

The shape overload returns a `torch.Tensor` sharing the input storage and preserving dtype, device and logical element order. An in-place edit to a shared value is visible through both views. Call `clone()` for an independent copy.

The element count must stay the same. A contiguous input can be split or merged into any valid shape. For a noncontiguous tensor, merging adjacent axes depends on their strides. Two adjacent axes with sizes greater than one generally need `stride[i] == size[i+1] * stride[i+1]` to merge. Inserting a size-one axis can still succeed.

Incompatible strides raise `RuntimeError` in the compatibility layer. If copying is acceptable, use [reshape](torch-tensor-reshape.en.md) or call [contiguous](torch-tensor-contiguous.en.md) first. A separate overload, `x.view(torch.int32)`, reinterprets the underlying bytes. To convert numeric values to integers, use `x.to(torch.int32)`.

## Example

After transposition the shape is `(3, 2)` and strides are `(1, 3)`. A leading axis of size one can share the original storage, but the two existing axes cannot merge directly.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1, 2, 3], [4, 5, 6]], device="cpu")
t = x.transpose(0, 1)
v = t.view(1, 3, 2)
assert tuple(v.shape) == (1, 3, 2)
assert v.data_ptr() == x.data_ptr()
assert v.tolist() == [[[1, 4], [2, 5], [3, 6]]]
try:
    t.view(-1)
except RuntimeError as error:
    assert "stride" in str(error)
else:
    raise AssertionError("Expected incompatible strides")
flat = t.contiguous().view(-1)
assert flat.tolist() == [1, 4, 2, 5, 3, 6]
print(flat.tolist())
```
