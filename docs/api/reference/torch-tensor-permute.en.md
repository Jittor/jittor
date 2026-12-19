# torch.Tensor.permute

`torch.Tensor.permute(*dims)`

<!-- implementation -->

Reorder all axes in one operation. For example, `x.permute(0, 3, 1, 2)` converts a batch of images from `(N, H, W, C)` to the `(N, C, H, W)` order commonly used by convolutions. To swap just two axes, see [transpose](torch-tensor-transpose.en.md).

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `*dims` | integers or a sequence of integers | required | List input axes in output order, as separate arguments or one tuple. Negative indices count from the end. |

## Return value and indexing

Returns a tensor view sharing storage. Output axis i takes the size and stride of input axis `dims[i]`. Reordering axes preserves dtype and device but can produce a noncontiguous view. Use [contiguous](torch-tensor-contiguous.en.md) if a later operation requires contiguous storage.

Each input axis must appear exactly once. For a three-dimensional tensor, `-1` refers to axis 2, so `x.permute(0, 2, -1)` repeats an axis. Using `reshape` alone to reach the same shape would miss the required change in index mapping.

## Example

The image has one row of two pixels with three channels each. Moving channels to the second axis preserves the original pixel order within each channel.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[[[1, 2, 3], [4, 5, 6]]]], device="cpu")
y = x.permute(0, 3, 1, 2)
assert tuple(y.shape) == (1, 3, 1, 2)
assert y.tolist() == [[[[1, 4]], [[2, 5]], [[3, 6]]]]
assert y.data_ptr() == x.data_ptr()
assert y.permute(0, 2, 3, 1).tolist() == x.tolist()
print(y.tolist())
```
