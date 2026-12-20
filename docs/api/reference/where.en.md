# jittor.where

`jittor.where(condition=None, x=None, y=None, dtype=None, **kwargs)`

<!-- implementation -->

Supply just a condition to find every matching position. Supply `x` and `y` as well to select between two sets of values element by element. The first form gives coordinates and the second gives values.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `condition` | jt.Var | `None` | Supply a condition, typically a boolean tensor produced by a comparison. Coordinate lookup treats nonzero entries as true. |
| `x` | jt.Var, number or None | `None` | Value where the condition is true. Omit for coordinate lookup or pass a dtype string in this position. |
| `y` | jt.Var, number or None | `None` | Value where the condition is false. For value selection, supply both `x` and `y`. |
| `dtype` | str, Jittor cast function or None | `None` | Coordinate dtype only. Indices default to `int64`. Supplying a dtype for value selection raises `TypeError`. |
| `**kwargs` | Keyword arguments | Empty dictionary | Use `cond=...` as an alias for `condition=...`. Duplicate conditions or unknown keywords raise `TypeError`. |

## Coordinate lookup

For a nonscalar condition with `D` axes, `jt.where(condition)` returns `D` index vectors, each with length equal to the number of true entries. For a matrix unpack `rows, cols`. Match `i` has coordinates `(rows[i], cols[i])`. Even for a vector, use `indices, = jt.where(condition)` or take entry 0 of the result. Empty and all-false conditions yield zero-length index vectors. Their lengths depend on the data and reading them may require synchronization.

## Value selection and gradients

`jt.where(condition, x, y)` returns a `jt.Var` with the broadcast shape of the three inputs. A condition of shape `(B, 1)` with two branches of shape `(B, C)` selects entire rows. A zero-length axis in the broadcast shape gives an empty result. Matching branch dtypes are preserved.

Each floating-point branch receives gradients where selected. Contributions sum over broadcast axes. The condition and discrete coordinates are not differentiated. For filling true positions with a single constant, see [masked_fill](masked-fill.en.md).

## Example

Find coordinates of positive entries and then replace other values with zeros. Summing the result sends gradients only to the original positive positions.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[-2., 4., 0.], [3., -1., 5.]])
positive = x > 0
rows, cols = jt.where(positive)
assert str(rows.dtype) == str(cols.dtype) == "int64"
assert rows.tolist() == [0, 1, 1] and cols.tolist() == [1, 0, 2]
out = jt.where(positive, x, jt.zeros_like(x))
dx = jt.grad(out.sum(), x)
assert out.sync().location() == "cpu"
assert out.tolist() == [[0., 4., 0.], [3., 0., 5.]]
assert dx.tolist() == [[0., 1., 0.], [1., 0., 1.]]
```
