# torch.Tensor.contiguous

`torch.Tensor.contiguous(memory_format=None)`

<!-- implementation -->

Arrange a tensor contiguously in a specified memory format. When strides after [transpose](torch-tensor-transpose.en.md) cannot be merged directly, use `x.contiguous().view(-1)` to flatten the current logical order.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `memory_format` | memory format or None | `None` | Defaults to `torch.contiguous_format`. Five-dimensional tensors also accept `torch.channels_last_3d`. |

## Return value and compatibility

Returns a `torch.Tensor` with the same shape, dtype, device and value at each logical index. If the tensor already has the requested layout, the method returns the original object. Otherwise it copies the values into new storage with the requested layout. Use `clone()` to guarantee an independent copy.

- In the default format, neighboring columns of a matrix typically occupy neighboring memory locations. Calling `contiguous()` after transposing packs the transposed rows together and preserves the transposed shape.
- `torch.channels_last_3d` requires five dimensions. Logical axes stay in `(N, C, D, H, W)` order with physical storage ordered as `(N, D, H, W, C)`.
- This method in the current compatibility layer raises `NotImplementedError` for other formats such as `torch.channels_last`. Use [permute](torch-tensor-permute.en.md) to change the logical axis order.

## Example

Swapping the axes shares storage with the original matrix. The subsequent contiguous tensor still has three rows and two columns, with strides `(2, 1)`.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1, 2, 3], [4, 5, 6]], device="cpu")
t = x.transpose(0, 1)
packed = t.contiguous()
assert not t.is_contiguous() and packed.is_contiguous()
assert tuple(packed.shape) == (3, 2) and tuple(packed.stride()) == (2, 1)
assert packed.tolist() == [[1, 4], [2, 5], [3, 6]]
assert packed.data_ptr() != t.data_ptr()
assert packed.contiguous() is packed
print(packed.tolist())
```
