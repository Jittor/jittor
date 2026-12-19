# torch.Tensor.unsqueeze

`torch.Tensor.unsqueeze(dim)`

<!-- implementation -->

Insert an axis of size one at a specified position. Common uses include adding a batch axis to a single `(C, H, W)` image and arranging weights as a column to scale matrix rows.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `dim` | int | required | Position of the new axis in the result. For an input of rank R, valid integers span `[-R-1, R]`. |

## Return value and broadcasting

Returns a `torch.Tensor` of rank `R+1`. The new axis has size one. Existing axes retain their order and sizes. Element count, dtype and device stay unchanged. An ordinary contiguous tensor can share storage without repeating elements.

Use `dim=0` to prepend an axis or `dim=-1` to append one. Negative indices use the output rank, so `-1` is equivalent to R. For a vector of length B, `unsqueeze(0)` gives `(1, B)` and `unsqueeze(-1)` gives `(B, 1)`. The latter broadcasts across a `(B, H)` matrix to apply one weight per sample. Use [squeeze](torch-tensor-squeeze.en.md) to remove the new axis.

## Example

Arrange two weights in a column and multiply all features of each sample by its own weight.

```python
from jittor.compat.shim import activate
activate()
import torch

weights = torch.tensor([2., 3.], device="cpu")
features = torch.tensor([[1., 2., 3.], [4., 5., 6.]], device="cpu")
column = weights.unsqueeze(-1)
scaled = features * column
assert tuple(column.shape) == (2, 1) and column.tolist() == [[2.], [3.]]
assert tuple(scaled.shape) == (2, 3)
assert scaled.tolist() == [[2., 4., 6.], [12., 15., 18.]]
print(scaled.tolist())
```
