# jittor.linspace

`jittor.linspace(start, end, steps)`

<!-- implementation -->

Sample a specified number of evenly spaced points between two endpoints. Use this for interpolation coefficients, sampling grids or descending schedules. `steps` counts points, so dividing an interval into four segments takes five points.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `start` | int or float | Required | Starting value. A one-point result contains this value alone. |
| `end` | int or float | Required | Final value. Set it below the start for descending order. Included when there are at least two points. |
| `steps` | int or single-element jt.Var | Required | Nonnegative point count. Tensor arguments are read with `int(steps.item())`, which may synchronize computation. |

## Return value and boundary cases

Returns a one-dimensional `jt.Var` of shape `(steps,)`. The native signature has no `dtype` parameter.

| Point count | Behavior |
|---|---|
| `steps >= 2` | Spacing is `(end - start) / (steps - 1)`. Ordinary Python numbers produce a `float32` sequence under default settings. |
| `steps == 1` | Returns `jt.array([start])`. The start determines the dtype, so a small Python integer gives `int32`. |
| `steps == 0` | Returns a zero-length `float32` vector. |
| `steps < 0` | Raises `RuntimeError`. |

## Endpoint precision

With at least two points, the last entry uses `end` converted directly to the result dtype. A sequence descending from 1 to 0 therefore ends at exactly 0. Interior points remain subject to floating-point rounding. Compare them with a tolerance. To control the increment and exclude the endpoint, use [arange](arange.en.md).

## Example

Generate four weights descending from 1 to 0 to decrease an initial value of 9 linearly to 0. Check interior values with a tolerance and verify the one-point and empty cases.

```python
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
weights = jt.linspace(1., 0., 4).sync()
assert weights.location() == "cpu"
assert list(weights.shape) == [4] and str(weights.dtype) == "float32"
assert weights.tolist()[-1] == 0.
np.testing.assert_allclose((weights * 9.).numpy(), [9., 6., 3., 0.], atol=1e-6)
single = jt.linspace(2, 9, 1)
assert str(single.dtype) == "int32" and single.tolist() == [2]
empty = jt.linspace(2., 9., 0)
assert list(empty.shape) == [0] and str(empty.dtype) == "float32"
```
