# jittor.Var.std

`jittor.Var.std(x, dim=None, keepdim=False, keepdims=None)`

<!-- implementation -->

Compute the sample standard deviation. For N observations in a group, sum squared deviations from the group mean, divide by `N-1` and take the square root. The result measures spread in the same units as the observations.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `x` | jt.Var | required | Input tensor, supplied automatically in `x.std(...)`. Floating-point data is recommended. |
| `dim` | int or None | `None` | One axis to reduce. The default treats the entire tensor as one group. |
| `keepdim` | bool | `False` | Keep each reduced axis with length 1. |
| `keepdims` | bool or None | `None` | Overrides `keepdim` when given a Boolean value. |

## Return value and correction

Returns a `jt.Var`. For shape `(B, C)`, `x.std(1)` gives `(B,)` and `x.std(1, keepdim=True)` gives `(B, 1)`. When `dim=None`, `x.std()` returns a scalar of shape `()`. For the same input, `x.std(keepdim=True)` retains both axes and returns shape `(1, 1)`.

Use at least two observations per group for a meaningful sample standard deviation. Complex inputs use squared magnitudes of deviations. This method fixes the denominator at `N-1`, while [var](var-var.en.md) defaults to N. For population standard deviation use `x.var(dim=1).sqrt()`. For sample standard deviation across several axes, use `x.var(dims=(1, 2), correction=1).sqrt()`.

## Example

The first row has mean 3 and squared deviations summing to 8. Dividing by 2 and taking the square root gives 2. All values in the second row are identical, giving zero standard deviation.

```python
import jittor as jt

jt.flags.use_cuda = 0
import numpy as np

x = jt.array([[1., 3., 5.], [4., 4., 4.]])
s = x.std(dim=1, keepdim=True)
assert s.sync().location() == "cpu" and tuple(s.shape) == (2, 1)
np.testing.assert_allclose(s.numpy(), [[2.], [0.]], atol=1e-6)
overall = x.std()
assert tuple(overall.shape) == ()
np.testing.assert_allclose(overall.item(), np.std(x.numpy(), ddof=1), atol=1e-6)
retained = x.std(keepdim=True)
assert tuple(retained.shape) == (1, 1)
np.testing.assert_allclose(retained.numpy(), np.std(x.numpy(), ddof=1, keepdims=True), atol=1e-6)
print(s.tolist())
```
