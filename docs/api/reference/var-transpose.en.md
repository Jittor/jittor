# jittor.Var.transpose

`jittor.Var.transpose(x, *dim)`

<!-- implementation -->

Swap two axes of a tensor. For matrices of shape `(B, M, N)`, `x.transpose(-2, -1)` transposes each matrix while keeping the batch on axis 0. The equivalent function call is [jt.transpose(x, -2, -1)](transpose.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Input tensor, passed automatically by `x.transpose(...)`. |
| `*dim` | int, tuple or list | Reverse all axes | Two separate integers identify axes to swap. A single sequence gives a full permutation. Negative indices start at `-1` for the last axis. |

## Return value and call forms

Returns a `jt.Var` with reordered axes and the same dtype and element count. For an input of shape `(2, 3, 4)`, the following calls have different effects.

| Call | Output shape | Effect |
|---|---|---|
| `x.transpose(0, 1)` | `(3, 2, 4)` | Swap the first two axes |
| `x.transpose(-2, -1)` | `(2, 4, 3)` | Swap the last two axes |
| `x.transpose()` | `(4, 3, 2)` | Reverse all axes, moving the batch axis too |
| `x.transpose((1, 2, 0))` | `(3, 4, 2)` | Apply a full permutation |

Swapping the same pair twice restores the original order. For complex matrices, swapping axes preserves complex values. Apply `.conj()` as well for a conjugate transpose. If a later operation requires contiguous memory, use [contiguous](var-contiguous.en.md). Reshaping alone cannot undo an axis permutation.

## Example

Each of two sequences has two time steps and three features. Swap the last two axes to read each feature over time, then check the reverse swap and the no-argument form.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]])
features = x.transpose(-2, -1).sync()
assert features.location() == "cpu"
assert list(features.shape) == [2, 3, 2]
assert features.tolist()[1] == [[7, 10], [8, 11], [9, 12]]
assert features.transpose(1, 2).tolist() == x.tolist()
assert list(x.transpose().shape) == [3, 2, 2]
```
