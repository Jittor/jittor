# jittor.arange

`jittor.arange(start=0, end=None, step=1, dtype=None)`

<!-- implementation -->

Generate a one-dimensional sequence with fixed spacing. Use it for position indices or regularly spaced samples. With one argument, the argument gives the stopping value. For example, `jt.arange(4)` produces `[0, 1, 2, 3]`.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `start` | int, float or single-element jt.Var | `0` | First term when `end` is supplied. With `end=None`, this becomes the stopping value and the sequence starts at zero. |
| `end` | int, float, single-element jt.Var or None | `None` | Exclusive stopping boundary. |
| `step` | int, float or single-element jt.Var | `1` | Nonzero increment. Use a positive value to ascend and a negative value to descend. |
| `dtype` | str, Jittor cast function or None | `None` | Result dtype. Ordinary integer arguments default to `int32`. A floating-point bound or increment selects `float32` by default. |

## Return value and length

Returns a one-dimensional `jt.Var`. Term `i` is computed as `start + i * step`, starting at `i = 0`. Positive increments keep terms below `end` and negative increments keep them above `end`. Equal bounds give shape `(0,)`. Match the step direction to the interval. The current length calculation uses floor division. A Python numeric `step=0` raises `ZeroDivisionError` and the wrong direction can produce an invalid length.

## Types and precision

- For integer IDs beyond the signed 32-bit range, pass `dtype='int64'` at creation. Integer arguments then use 64-bit arithmetic. Casting afterwards may come too late to prevent overflow.
- Rounding with floating-point bounds or steps can affect the final term and length. Use `dtype='float64'` for higher arithmetic precision. For a fixed number of points including the endpoint, use [linspace](linspace.en.md).
- Tensor bounds and steps are read as Python values with `.item()`, which may synchronize computation. The result has no gradient path to these arguments.

## Example

Create zero-based positions, descending indices and samples a quarter unit apart. Then check the precision of large integer IDs.

```python
import jittor as jt

jt.flags.use_cuda = 0
positions = jt.arange(4).sync()
assert positions.location() == "cpu" and str(positions.dtype) == "int32"
assert positions.tolist() == [0, 1, 2, 3]
assert jt.arange(5, -1, -2).tolist() == [5, 3, 1]
quarter = jt.arange(0, 1, 0.25)
assert str(quarter.dtype) == "float32"
assert quarter.tolist() == [0., 0.25, 0.5, 0.75]
start = 2**40
ids = jt.arange(start, start + 6, 2, dtype="int64")
assert ids.tolist() == [start, start + 2, start + 4]
assert jt.arange(0).numel() == 0
```
