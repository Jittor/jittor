# jittor.Var.squeeze

`jittor.Var.squeeze(x, dim=None)`

<!-- implementation -->

Remove axes of length one. For classifier output of shape `(N, 1)`, use `x.squeeze(-1)` to obtain scores of shape `(N,)` while preserving the batch axis even when only one sample is present.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Input tensor supplied automatically by `x.squeeze(...)`. |
| `dim` | int, tuple, list or None | `None` | Check all axes by default or specify one or more original axes. Negative indices count from the end. |

## Return value and boundary cases

Returns a `jt.Var`. Only selected axes of length one disappear. Axes of length zero or greater than one remain. If no explicitly selected axis qualifies, the current implementation returns the input directly. Removing all axes gives a scalar `()` containing one element.

Multiple indices refer to the shape before any removal. For example, `x.squeeze((0, 2))` turns `(1, 3, 1)` into `(3,)`. A repeated axis raises `RuntimeError`, even with a negative index as in `(2, -1)` on a rank-three tensor. Out-of-range indices raise `IndexError`. Restore a singleton axis with [unsqueeze](var-unsqueeze.en.md).

## Example

For a one-sample batch, compare removing the final axis with removing all singleton axes. Then check that an empty batch keeps its length-zero axis.

```python
import jittor as jt

jt.flags.use_cuda = 0
scores = jt.array([[0.75]])
batch = scores.squeeze(-1).sync()
assert batch.location() == "cpu"
assert batch.tolist() == [0.75]
scalar = scores.squeeze()
assert list(scalar.shape) == [] and scalar.item() == 0.75
features = jt.array([[[1], [2], [3]]])
assert features.squeeze((0, 2)).tolist() == [1, 2, 3]
assert list(jt.zeros(0, 1).squeeze().shape) == [0]
```
