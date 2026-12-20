# jittor.amin

`jittor.amin(input, dim=None, keepdim=False, keepdims=None)`

<!-- implementation -->

Take minima over one or more axes. Retaining reduced axes lets you subtract each group's minimum directly from the original data. For example, remove a separate baseline from each sensor in a batch of readings.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | jt.Var | Required | Real input tensor. Each axis being reduced must have at least one element. |
| `dim` | int, tuple, list or None | `None` | Compare all entries by default. Supply multiple axes together through `dim`, for example `(0, 2)`. Negative indices are supported. |
| `keepdim` | bool | `False` | Remove the selected axes by default or retain each at length 1 with `True`. |
| `keepdims` | bool or None | `None` | Overrides `keepdim` when set to a non-`None` value. |

## Return value and axis selection

Returns a `jt.Var` containing only minimum values. Consider shape `(B, C, T)` for batches, sensors and time.

| Call | Shape | Meaning |
|---|---|---|
| `jt.amin(x, dim=-1)` | `(B, C)` | Minimum per sensor in each sample |
| `jt.amin(x, dim=(0, 2), keepdim=True)` | `(1, C, 1)` | Minimum per sensor across samples and time |
| `jt.amin(x)` | `()` | Minimum of all readings |

The native implementation calls [min](min.en.md). Use `dim=(0, 2)` to reduce two axes in one operation. For indices and values along a single axis, use [argmin](argmin.en.md). An empty group has no minimum, so reducing a length-zero axis raises an error.

## Gradients and example

Reduce two nonadjacent axes together. The first sensor reaches its minimum once in each sample. Both positions receive half the gradient. The second sensor has a unique minimum.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[[1., 4.], [8., 6.]], [[3., 1.], [5., 7.]]])
baseline = jt.amin(x, dim=(0, 2), keepdim=True)
dx = jt.grad(baseline.sum(), x)
assert baseline.sync().location() == "cpu"
assert list(baseline.shape) == [1, 2, 1] and baseline.tolist() == [[[1.], [5.]]]
assert (x - baseline).tolist() == [[[0., 3.], [3., 1.]], [[2., 0.], [0., 2.]]]
assert dx.tolist() == [[[0.5, 0.], [0., 0.]], [[0., 0.5], [1., 0.]]]
```
