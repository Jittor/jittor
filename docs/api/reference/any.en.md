# jittor.any

`jittor.any(x, dim=(), keepdims=False, keepdim=None)`

<!-- implementation -->

Test whether at least one element of each group is true. For example, summarize position-level error flags into sample-level flags. When every position must satisfy a condition, use [all](all.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Boolean or numeric tensor. Zero is false. Other values are true, including negative values and `NaN`. |
| `dim` | int, tuple or list | `()` | Axes to reduce. Defaults to testing all elements. Negative indices count from the end. |
| `keepdims` | bool | `False` | Remove reduced axes by default. Set to `True` to keep them at length 1. |
| `keepdim` | bool or None | `None` | Overrides `keepdims` when supplied with a non-`None` value. |

## Return value and boundaries

Returns a boolean `jt.Var`. Reducing axis 1 of a `(B, T)` input gives shape `(B,)` or `(B, 1)` with `keepdim=True`. An all-false or empty group returns `False`. The logical result does not propagate gradients to the input.

Omitting axes and supplying `dim=()` both perform a global test. In the [torch.any](torch-any.en.md) compatibility interface, an explicit empty tuple converts individual values to truth values. To identify matching samples, pass the reduced flags to [where](where.en.md) for their coordinates. To count matches, use [sum](sum.en.md) on the boolean condition.

## Example

Use negative readings to mark missing data. Only rows two and three contain missing entries. Obtain row flags, matching row indices and a global test.

```python
import jittor as jt

jt.flags.use_cuda = 0
data = jt.array([[0, 2], [-1, 3], [4, -1]])
missing = data < 0
flags = jt.any(missing, dim=1).sync()
assert flags.location() == "cpu" and list(flags.shape) == [3]
assert flags.tolist() == [False, True, True]
ids, = jt.where(flags)
assert ids.tolist() == [1, 2]
assert jt.any(missing).item()
assert list(jt.any(missing, dim=1, keepdim=True).shape) == [3, 1]
```
