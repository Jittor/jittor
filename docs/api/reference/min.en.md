# jittor.min

`jittor.min(x: Var, dim: int, keepdims: bool=False)`

<!-- implementation -->

Find the minimum in each group along an axis. For a distance matrix with one row per query, reducing the column axis gives each query's nearest distance. To obtain candidate indices as well, see [argmin](argmin.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Real input tensor. The selected axis must be nonempty. |
| `dim` | int | Required for one axis | Axis to compare. Use `-1` for the last axis. Omitting the axis selects the global overload. |
| `keepdims` | bool | `False` | Remove the reduced axis by default. Set to `True` to retain it at size 1. The alias `keepdim` is accepted. |

## Return value and overloads

Returns a `jt.Var` containing only minimum values. `jt.min(x)` returns a scalar global minimum. The multi-axis form takes `dims`, so `jt.min(x, dims=(1, 2))` reduces `(B, H, W)` to `(B,)`. Use `dims=()` for all axes. A lower-level overload also accepts axis bit masks via `dims_mask` and `keepdims_mask`.

The position of an empty axis matters. On input of shape `(0, 3)`, reducing axis 1 gives an empty vector. Reducing axis 0 would require selecting a minimum from an empty group and raises an error.

## Gradients and migration

Equal minima share the gradient for their group equally. Use `jt.minimum(x, y)` for elementwise comparison. The axis form of [torch.min](torch-min.en.md) returns `(values, indices)`. Native `jt.min` returns only the values.

## Example

Each column is a product and each row a store. Reducing axis 0 gives the lowest price per product. Both stores quote the same price for the final product and split its gradient.

```python
import jittor as jt

jt.flags.use_cuda = 0
prices = jt.array([[4., 9., 3.], [6., 5., 3.]])
best = jt.min(prices, 0)
dx = jt.grad(best.sum(), prices)
assert best.sync().location() == "cpu" and list(best.shape) == [3]
assert best.tolist() == [4., 5., 3.]
assert jt.min(prices).item() == 3.
assert dx.tolist() == [[1., 0., 0.5], [0., 1., 0.5]]
```
