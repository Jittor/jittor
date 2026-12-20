# jittor.argmin

`jittor.argmin(x, dim: int, keepdims: bool=False, keepdim=None)`

<!-- implementation -->

Find the index and value of each minimum. For distances from samples to centers, one call gives the nearest center ID and shortest distance for every sample.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Input tensor. Each slice being compared must contain at least one element. |
| `dim` | int | Required | Axis to search. Negative indices count from the end. For a global index, flatten first and use axis 0. |
| `keepdims` | bool | `False` | Retain the reduced axis at length 1 when enabled. |
| `keepdim` | bool or None | `None` | Overrides `keepdims` when supplied with a non-`None` value. Prefer a single spelling. |

## Return value and indices

Returns `(indices, values)` with indices first. The native CPU implementation uses zero-based `int32` indices. Values retain the input dtype. Both results share the same shape. For input `(B, C)`, `dim=1` gives two tensors of shape `(B,)` or `(B, 1)` with `keepdims=True`. With `dim=0`, each column gives a row index and its minimum.

- An invalid or empty selected axis raises `IndexError`. Native `argmin` requires an integer axis. For a global query use `jt.argmin(x.flatten(), 0)` to obtain a flat index.
- [torch.argmin](torch-argmin.en.md) returns only indices. For values alone in native Jittor use [min](min.en.md).
- Gradients through the values go to the selected elements. Integer indices are not differentiated. The CPU implementation selects the first of tied finite minima. In contrast, `jt.min` divides the gradient equally among ties.

## Example

Keep the column axis so the indices work directly with [gather](gather.en.md). Compare the nearest center IDs per row with the flat index of the global minimum.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[8., 2., 5.], [1., 7., 4.]])
ids, distances = jt.argmin(x, -1, keepdims=True)
dx = jt.grad(distances.sum(), x)
assert distances.sync().location() == "cpu" and str(ids.dtype) == "int32"
assert list(ids.shape) == list(distances.shape) == [2, 1]
assert ids.tolist() == [[1], [0]] and distances.tolist() == [[2.], [1.]]
assert jt.gather(x, 1, ids).tolist() == distances.tolist()
assert dx.tolist() == [[0., 1., 0.], [1., 0., 0.]]
pos, nearest = jt.argmin(x.flatten(), 0)
assert pos.item() == 3 and nearest.item() == 1.
```
