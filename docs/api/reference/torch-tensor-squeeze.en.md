# torch.Tensor.squeeze

`torch.Tensor.squeeze(dim=None)`

<!-- implementation -->

Remove axes of size one. For one score per sample, `scores.squeeze(-1)` converts `(B, 1)` to `(B,)` and preserves the batch axis even when the last batch has one sample.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `dim` | int, tuple or list of ints, or None | `None` | Check only the specified original axes. Negative indices count from the end. Omitting the argument checks every axis. |

## Return value and edge cases

Returns a `torch.Tensor`. Only selected axes of size one disappear. Element order, dtype and device stay unchanged. Selecting an axis larger than one removes no elements. Zero-length axes also survive, so applying `squeeze()` to shape `(0, 1, 3)` gives `(0, 3)`.

When every dimension has size one, `squeeze()` gives a scalar tensor of shape `()`. Multiple indices refer to the original shape simultaneously. Repeating an axis raises `RuntimeError`, and an out-of-range axis raises `IndexError`. Use [unsqueeze](torch-tensor-unsqueeze.en.md) to insert a size-one axis at a specific position.

## Example

The input of shape `(1, 2, 1)` holds two scores for one sample. Removing only the last axis preserves the batch dimension.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[[10], [20]]], device="cpu")
scores = x.squeeze(-1)
vector = x.squeeze()
assert tuple(scores.shape) == (1, 2)
assert scores.tolist() == [[10, 20]]
assert tuple(vector.shape) == (2,) and vector.tolist() == [10, 20]
assert tuple(x.squeeze(1).shape) == (1, 2, 1)
print(scores.tolist(), vector.tolist())
```
