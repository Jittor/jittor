# jittor.Var.all

`jittor.Var.all(x, dim=(), keepdims=False, keepdim=None)`

<!-- implementation -->

Test whether every element in each group is true. For example, `(scores >= 0).all(-1)` checks whether each sample has only nonnegative scores.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `x` | jt.Var | required | Input tensor, supplied automatically in `x.all(...)`. |
| `dim` | int, tuple or list | `()` | Axes to reduce. Negative indices are accepted. The default empty tuple selects every axis. |
| `keepdims` | bool | `False` | Keep reduced axes with length one. |
| `keepdim` | bool or None | `None` | Takes precedence over `keepdims` when given a Boolean value. |

## Return value and truth rules

Returns a Boolean `jt.Var`. For example, reducing a `(B, T, C)` input over `dim=(1, 2)` gives shape `(B,)` or `(B, 1, 1)` with reduced axes retained. A full reduction returns a scalar by default. Use [item](var-item.en.md) to read a Python Boolean.

Numeric inputs are tested with `x != 0`, so negative values and NaN count as true. An empty slice gives `True`. If a single match per group is sufficient, use [any](var-any.en.md).

## Example

Each row has three checks. Only the first passes all three. Keep the last axis for one Boolean per row.

```python
import jittor as jt

jt.flags.use_cuda = 0
scores = jt.array([[0., 3., 1.], [4., -2., 1.]])
passed = (scores >= 0).all(dim=-1, keepdims=True)
assert passed.sync().location() == "cpu" and str(passed.dtype) == "bool"
assert tuple(passed.shape) == (2, 1)
assert passed.tolist() == [[True], [False]]
assert not passed.all().item()
print(passed.tolist())
```
