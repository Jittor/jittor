# jittor.max

`jittor.max(x: Var, dim: int, keepdims: bool=False)`

<!-- implementation -->

Take the maximum over all elements or selected axes. For scores of shape `(B, C)`, `jt.max(scores, dim=1)` gives the highest score per sample. Use [argmax](argmax.en.md) for class indices.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Real input tensor. Each axis being compared must have positive length. |
| `dim` | int | Required for one axis | Axis to search. Negative indices are supported. Omitting the axis selects the global overload below. |
| `keepdims` | bool | `False` | Remove reduced axes by default. Set to `True` to retain them at size 1. The spelling `keepdim` is also accepted. |

## Overloads and return value

Returns a `jt.Var` containing only maximum values. The signature above shows the single-axis overload. Other common forms are shown below.

| Call | Result for shape `(N, C, H, W)` |
|---|---|
| `jt.max(x)` | Scalar global maximum |
| `jt.max(x, dims=(2, 3))` | `(N, C)` spatial maximum per channel |
| `jt.max(x, dim=1, keepdims=True)` | `(N, 1, H, W)` channel maximum per spatial location |

The multi-axis overload defaults to `dims=()`, meaning all axes. Another overload uses bit masks `dims_mask` and `keepdims_mask`. An empty group has no maximum, so reducing an axis of length zero raises an error.

## Gradients and related interfaces

Tied maxima split the incoming gradient equally. To obtain a single winning index, use `indices, values = jt.argmax(x, dim)`. The axis form of [torch.max](torch-max.en.md) returns `(values, indices)`. Use `jt.maximum(x, y)` for native elementwise comparison of two tensors.

## Example

Keep the column axis for row maxima so each row can shift its highest score to zero. Two maxima in the first row each receive half the gradient.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[2., 5., 5.], [7., 4., 1.]])
peaks = jt.max(x, dim=1, keepdims=True)
dx = jt.grad(peaks.sum(), x)
assert peaks.sync().location() == "cpu" and list(peaks.shape) == [2, 1]
assert peaks.tolist() == [[5.], [7.]] and jt.max(x).item() == 7.
assert (x - peaks).tolist() == [[-3., 0., 0.], [0., -3., -6.]]
assert dx.tolist() == [[0., 0.5, 0.5], [1., 0., 0.]]
```
