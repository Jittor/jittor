# torch.Tensor.flatten

`torch.Tensor.flatten(input, start_dim=0, end_dim=-1)`

<!-- implementation -->

Merge a consecutive range of axes into one. For a convolution output of shape `(B, C, H, W)`, use `x.flatten(1)` to preserve the batch axis and obtain `C*H*W` features per sample.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `input` | torch.Tensor | supplied by instance | The tensor on the left supplies this argument automatically. In `x.flatten(1)`, the 1 selects the starting axis. |
| `start_dim` | int | `0` | First axis to merge. Negative indices count from the end. |
| `end_dim` | int | `-1` | Last axis to merge, inclusive. Defaults to the final axis. |

## Return value and order

Returns a `torch.Tensor` whose merged size is the product of the selected sizes. Surrounding axes keep their order, and dtype and device stay the same. After resolving negative indices, the starting axis must precede or equal the ending axis. The default call merges all axes into one vector. A scalar becomes a tensor of shape `(1,)`.

Values follow the current logical order, with the last selected axis changing fastest. The compatibility layer merges axes through [reshape](torch-tensor-reshape.en.md), sharing storage when strides allow and copying if needed. To flatten features in a different axis order, apply [permute](torch-tensor-permute.en.md) first.

## Example

Merge the last two axes of two samples. Keeping the batch axis produces two rows of features. Omitting the starting axis produces a single vector.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], device="cpu")
features = x.flatten(1)
all_values = x.flatten()
assert tuple(features.shape) == (2, 4)
assert features.tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]]
assert tuple(all_values.shape) == (8,)
assert all_values.tolist() == [1, 2, 3, 4, 5, 6, 7, 8]
print(features.tolist())
```
