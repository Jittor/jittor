# torch.topk

`torch.topk(input, k, dim=-1, largest=True, sorted=True, *, out=None)`

<!-- implementation -->

Select the largest k entries in each slice or the smallest k with `largest=False`. The result includes their original positions, useful for candidate classes and nearest-neighbor searches.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Real-valued tensor to compare. |
| `k` | int | Required | Entries to retain per slice. A nonscalar input requires `0 <= k <= input.shape[dim]`. Otherwise the call raises `RuntimeError`. |
| `dim` | int | `-1` | Selection axis, defaulting to the last. Negative axes are allowed. An invalid axis raises `IndexError`. |
| `largest` | bool | `True` | Use `False` to choose the smallest k entries. |
| `sorted` | bool | `True` | Sort largest entries in descending order or smallest entries in ascending order. With `False`, avoid relying on the order. This implementation may still return sorted entries. |
| `out` | Pair of tensors or None | `None` | Keyword only. Supply `(values, indices)` on the input device. Values must match the input dtype and indices must be `torch.int64`. Buffers are resized as needed and populated. |

## Returns and boundary cases

Returns a named tuple `(values, indices)`. Both fields have the same shape. For nonscalar inputs the selected axis changes to size k and all other sizes stay unchanged. Values retain the input dtype. Indices are zero-based `torch.int64` positions along that axis. Use [`gather`](torch-gather.en.md) with those indices to retrieve the original values. Tie order is unspecified.

- For nonscalar inputs, `k=0` gives two tensors with zero length along the selected axis. An empty axis requires `k=0`.
- Scalar inputs accept only axis 0 or -1. The implementation returns a scalar value with scalar index zero for both `k=0` and `k=1`.
- Native [`jittor.topk`](topk.en.md) declares `dim=None`. The compatibility layer expects an integer axis and defaults to the last axis.

## Example finding the two closest candidates per query

Each row holds three distances for a query. Select two in ascending order and check that their indices retrieve the same values.

```python
from jittor.compat.shim import activate
activate()
import torch

dist = torch.tensor([[5., 2., 3.], [1., 8., 4.]], device="cpu")
nearest = torch.topk(dist, 2, dim=1, largest=False)
assert nearest.values.sync().location() == "cpu"
assert tuple(nearest.values.shape) == tuple(nearest.indices.shape) == (2, 2)
assert nearest.indices.dtype == torch.int64
assert nearest.indices.tolist() == [[1, 2], [0, 2]]
assert nearest.values.tolist() == [[2., 3.], [1., 4.]]
assert torch.gather(dist, 1, nearest.indices).tolist() == nearest.values.tolist()
print(nearest.indices.tolist())
```

```text
[[1, 2], [0, 2]]
```
