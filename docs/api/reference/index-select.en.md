# jittor.index_select

`jittor.index_select(input: jittor.jittor_core.Var, dim: int, indices: jittor.jittor_core.Var) -> jittor.jittor_core.Var`

<!-- implementation -->

Use one index vector to select entire slices along an axis. Reorder samples in a batch or take the same feature columns for every sample. The output follows the supplied order and allows repeated selections.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | jt.Var | Required | Source tensor with at least one axis. |
| `dim` | int | Required | Axis to select. Use `0` for slices on the first axis or `-1` for the final axis. |
| `indices` | jt.Var | Required | One-dimensional integer vector, preferably `int32` or `int64`, with values in `[0, input.shape[dim])`. |

## Return value and shapes

Returns a `jt.Var` with the input dtype and rank. Axis `dim` takes the length `indices.shape[0]` and other lengths stay unchanged. For input `(B, T, D)`, selecting `K` time steps along axis 1 yields `(B, K, D)` with the same `K` positions for every sample.

For a single position, supply a length-one vector such as `jt.array([2])`. The selected axis remains. A Python list raises `TypeError` and a scalar or matrix index raises `IndexError`. To select different columns for each row, use [gather](gather.en.md) with an index tensor of the input rank.

## Gradients and example

Each selected slice receives the corresponding output gradient. Multiple contributions to a slice accumulate. Indices are not differentiated. Both rows below select columns `2, 0, 2`, so the last column receives two gradient contributions.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1., 3., 5.], [2., 4., 6.]])
indices = jt.array([2, 0, 2], dtype="int32")
selected = jt.index_select(x, -1, indices)
dx = jt.grad(selected.sum(), x)
assert selected.sync().location() == "cpu"
assert selected.tolist() == [[5., 1., 5.], [6., 2., 6.]]
assert dx.tolist() == [[1., 0., 2.], [1., 0., 2.]]
one = jt.index_select(x, 0, jt.array([1]))
assert list(one.shape) == [1, 3] and one.tolist() == [[2., 4., 6.]]
```
