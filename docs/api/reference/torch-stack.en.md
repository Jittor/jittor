# torch.stack

`torch.stack(tensors, dim=0, *, axis=None, out=None)`

<!-- implementation -->

Insert a new axis and place equally shaped tensors along it in sequence. For example, stack several images into a batch. To extend an existing axis, see [`cat`](torch-cat.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `tensors` | Sequence of tensors | Required | At least one tensor. Every shape must match exactly. Prefer a common dtype and device. |
| `dim` | int | `0` | Position of the new axis in the output. For rank r inputs the range is `[-r-1, r]`. Use `-1` to append the new axis. |
| `axis` | int or None | `None` | Keyword only. Overrides `dim` when non-`None`. |
| `out` | Tensor or None | `None` | Keyword only. The compatibility layer assigns the result to this tensor and returns the same object. Match the result shape, dtype and device. |

## Returns and shapes

Returns a tensor with one more dimension than each input. The new axis has length K, the number of inputs. For inputs of shape `(H, W)` the output depends on the insertion point.

| New axis | Result | Interpretation |
|---|---|---|
| `dim=0` | `(K, H, W)` | One sample per input |
| `dim=1` | `(H, K, W)` | Group by input within each row |
| `dim=-1` | `(H, W, K)` | Store K values at each location |

Even one tensor gains a dimension. Like native [`jittor.stack`](stack.en.md), this function requires equal shapes and performs no padding. There is no `dtype` option. Convert inputs to the desired common dtype before stacking.

## Example aligning two sensor traces by time

Each trace contains three readings. Stacking at the end puts readings from the same time in one row.

```python
from jittor.compat.shim import activate
activate()
import torch

a = torch.tensor([2., 4., 6.], device="cpu")
b = torch.tensor([3., 5., 7.], device="cpu")
paired = torch.stack((a, b), axis=-1)
assert paired.sync().location() == "cpu" and tuple(paired.shape) == (3, 2)
assert paired.tolist() == [[2., 3.], [4., 5.], [6., 7.]]
assert tuple(torch.stack((a, b)).shape) == (2, 3)
print(paired.tolist())
```

```text
[[2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]
```
