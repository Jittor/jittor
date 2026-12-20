# torch.Tensor.count_nonzero

`torch.Tensor.count_nonzero(input, dim=None)`

<!-- implementation -->

Count nonzero entries, for example to measure valid positions per sample or count true entries in a comparison mask. The call `x.count_nonzero(dim=1)` shares its implementation with the top-level [`torch.count_nonzero(x, dim=1)`](torch-count-nonzero.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Numeric or boolean tensor supplied automatically by `x` in `x.count_nonzero()`. Pass it explicitly for `torch.Tensor.count_nonzero(x)`. |
| `dim` | int, sequence of ints or None | `None` | Count over the whole input by default. Select a single axis or multiple distinct axes. Negative indices are supported. |

## Returns and counting rules

Returns an integer tensor. The default global count is a scalar. For shape `(B, H, W)`, `dim=2` gives `(B, H)` and `dim=(1, 2)` gives `(B,)`. Selected axes are removed from the result.

- Entries count when `x != 0`. Negative values, tiny nonzero values and `NaN` all count. Only `True` entries count in a boolean tensor. For a tolerance, first form `x.abs() > tol` and count that mask.
- This method has no `keepdim`, `axis`, `dtype` or `out` option. To retain a reduced dimension, use [`(x != 0).sum(dim=d, keepdim=True)`](torch-tensor-sum.en.md).
- For a test of whether any entry is nonzero, see [`any`](torch-tensor-any.en.md).

## Example counting nonzero pixels per image

Each image has two rows and two columns. Reduce both spatial axes together, then compare the sum of per-image counts with the global result.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[[1., 0.], [0., -2.]], [[3., 4.], [0., 5.]]], device="cpu")
counts = x.count_nonzero(dim=(1, 2))
assert counts.sync().location() == "cpu" and tuple(counts.shape) == (2,)
assert counts.tolist() == [2, 3]
assert x.count_nonzero().item() == counts.sum().item() == 5
print(counts.tolist())
```

```text
[2, 3]
```
