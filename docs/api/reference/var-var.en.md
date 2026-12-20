# jittor.Var.var

`jittor.Var.var(x, dim=None, dims=None, unbiased=False, keepdims=False, keepdim=None, correction=None)`

<!-- implementation -->

Measure the spread of values around their mean. By default the population variance divides each group's sum of squared deviations by its element count N. To estimate population variance from a sample, use `unbiased=True` or `correction=1`.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `x` | jt.Var | required | Input tensor, supplied automatically in `x.var(...)`. Floating-point data is recommended. |
| `dim` | int or None | `None` | Reduce one axis. Negative indices count from the end. |
| `dims` | sequence of ints or None | `None` | Reduce several axes together. Use a nonempty sequence of distinct axes. Mutually exclusive with `dim`. |
| `unbiased` | bool | `False` | Use denominator `N-1` when enabled. Defaults to N. |
| `keepdims` | bool | `False` | Keep each reduced axis with size one. |
| `keepdim` | bool or None | `None` | Overrides `keepdims` when given a Boolean value. |
| `correction` | int, float or None | `None` | Takes precedence over `unbiased` when specified. The denominator becomes `max(0, N-correction)`. |

## Return value and denominator

Returns a `jt.Var`. N is the product of the reduced axis lengths. Omitting both `dim` and `dims` selects all elements and gives a scalar by default. For shape `(B, H, W)`, calling `x.var(dims=(1, 2), keepdims=True)` produces shape `(B, 1, 1)` with `H*W` elements per group.

Complex inputs use squared magnitudes of deviations, giving real variances. Keep the effective denominator positive to avoid NaN or infinity. Use `correction=1` to compare with squared [std](var-std.en.md). For a single axis, pass the correction by keyword to avoid accidentally supplying `dims`.

## Example

Squared deviations in the first row sum to 8. A denominator of 3 gives a population variance of `8/3`. A denominator of 2 gives a sample variance of 4. Both variances are zero for the constant second row.

```python
import jittor as jt

jt.flags.use_cuda = 0
import numpy as np

x = jt.array([[1., 3., 5.], [4., 4., 4.]])
population = x.var(dim=1)
sample = x.var(dim=1, correction=1, keepdims=True)
assert population.sync().location() == sample.sync().location() == "cpu"
assert tuple(population.shape) == (2,) and tuple(sample.shape) == (2, 1)
np.testing.assert_allclose(population.numpy(), [8. / 3., 0.], atol=1e-6)
np.testing.assert_allclose(sample.numpy(), [[4.], [0.]], atol=1e-6)
np.testing.assert_allclose(sample.numpy(), x.var(dim=1, unbiased=True, keepdim=True).numpy())
print(sample.tolist())
```
