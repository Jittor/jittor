# jittor.count_nonzero

`jittor.count_nonzero(input, dim=None)`

<!-- implementation -->

Count nonzero entries. Use this to check how many positions in each feature map are active or how many samples a boolean mask marks as valid. Each nonzero entry contributes one, regardless of sign.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | jt.Var | Required | Numeric or boolean tensor. For booleans, only `True` entries contribute. |
| `dim` | int, tuple, list or None | `None` | Count across the entire input by default. Supply an axis or sequence of axes for grouped counts. Negative indices are supported. |

## Return value and dtype

Returns an integer `jt.Var`. Omitting axes gives a scalar. For shape `(B, H, W)`, `dim=-1` gives row counts of shape `(B, H)` and `dim=(1, 2)` gives per-sample counts of shape `(B,)`. Empty groups contribute zero.

This function accepts neither `keepdim` nor `keepdims`. To count over both spatial axes while retaining them, use `jt.sum((x != 0).int32(), dims=(1, 2), keepdims=True)`. The current CPU implementation sums an `int32` mask. Count dtypes can vary by backend. For counts that may exceed the 32-bit range, convert the mask to `int64` before calling [sum](sum.en.md).

## Comparison rule and example

The test is `input != 0`. Tiny nonzero floating-point values and `NaN` contribute to the count. Use `jt.count_nonzero(jt.abs(x) > eps)` to ignore small magnitudes. Counts are discrete and provide no input gradient. For coordinates of matching entries, use [where](where.en.md).

Count both nonzero and zero elements per sample, then compute row counts of nonzero values.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[[0., -2.], [0., 3.]], [[1., 2.], [4., 0.]]])
active = jt.count_nonzero(x, dim=(1, 2)).sync()
zeros = jt.count_nonzero(x == 0, dim=(1, 2))
assert active.location() == "cpu" and list(active.shape) == [2]
assert active.tolist() == [2, 3] and zeros.tolist() == [2, 1]
assert (active + zeros).tolist() == [4, 4]
assert jt.count_nonzero(x, dim=-1).tolist() == [[1, 1], [2, 1]]
assert jt.count_nonzero(x).item() == 5
```
