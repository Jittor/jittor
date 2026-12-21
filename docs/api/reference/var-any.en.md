# jittor.Var.any

`jittor.Var.any(x, dim=(), keepdims=False, keepdim=None)`

<!-- implementation -->

Test whether at least one element in each group is true. For a mask of valid positions, reducing the time axis identifies sequences with at least one valid token.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `x` | jt.Var | required | Input tensor, supplied automatically in `x.any(...)`. |
| `dim` | int, tuple or list | `()` | Axes to reduce. Negative indices are accepted. The default empty tuple selects every axis. |
| `keepdims` | bool | `False` | Keep reduced axes with length one. |
| `keepdim` | bool or None | `None` | Takes precedence over `keepdims` when given a Boolean value. |

## Return value and truth rules

Returns a Boolean `jt.Var`. For example, reducing a `(B, T, C)` input over `dim=(1, 2)` gives shape `(B,)` or `(B, 1, 1)` with reduced axes retained. A full reduction returns a scalar by default. Use [item](var-item.en.md) to read a Python Boolean.

Numeric inputs are tested with `x != 0`, so negative values and NaN count as true. An empty slice gives `False`. To require every element to satisfy the condition, use [all](var-all.en.md).

## Example

Zero marks an invalid position and nonzero values mark valid ones. The first sequence contains only zeros. The other two have at least one valid position.

```python
import jittor as jt

jt.flags.use_cuda = 0
mask = jt.array([[0, 0], [0, 2], [-1, 0]])
active = mask.any(dim=1)
assert active.sync().location() == "cpu" and str(active.dtype) == "bool"
assert tuple(active.shape) == (3,)
assert active.tolist() == [False, True, True]
assert active.any().item()
print(active.tolist())
```
