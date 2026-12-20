# jittor.var

`jittor.var(x, dim=None, dims=None, unbiased=False, keepdims=False, keepdim=None, correction=None)`

<!-- implementation -->

Measure the variance of observations around their mean. Native `jt.var` divides the sum of squared deviations by the element count `N` by default. Use `correction=1` for the sample variance estimate. The lowercase function name differs from the tensor type [jt.Var](../var.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Numeric tensor. Prefer floating-point values for real data. Complex inputs use squared magnitudes of deviations. |
| `dim` | int or None | `None` | Reduce a single axis. When both `dim` and `dims` are `None`, calculate the global variance. |
| `dims` | tuple, list or None | `None` | For multiple axes use a nonempty sequence of distinct axes. Supplying both `dim` and `dims` raises `ValueError`. |
| `unbiased` | bool | `False` | When `correction` is omitted, `False` uses denominator `N` and `True` uses `N - 1`. |
| `keepdims` | bool | `False` | Set to `True` to keep reduced axes at length 1. |
| `keepdim` | bool or None | `None` | Overrides `keepdims` when supplied with a non-`None` value. |
| `correction` | int, float or None | `None` | An explicit correction takes precedence over `unbiased` and uses denominator `max(N - correction, 0)`. |

## Return value, shapes and correction

Returns a `jt.Var` with one variance per group. For input `(B, C, H, W)`, `dims=(2, 3)` gives groups of size `H * W` and output shape `(B, C)` or `(B, C, 1, 1)` with retained axes. A global variance defaults to a scalar.

Use a positive denominator for finite results. With a zero denominator, a zero sum of squared deviations gives `NaN` and a positive sum can give infinity. For a nonempty real group with positive denominator, the derivative with respect to each entry is `2 * (x - mean) / denominator`.

## Standard deviation and Torch compatibility

Native [std](std.en.md) uses the fixed denominator `N - 1`. To compare variance with squared standard deviation, set `correction=1` on the variance. The compatibility interface `torch.var` defaults to correction 1 and rejects specifying both `unbiased` and `correction`. Specify the intended correction when porting code.

## Example

The first row has a sum of squared deviations of 8. Denominators of 2 and 1 give variances of 4 and 8 respectively. The second row has equal entries and zero variance.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1., 5.], [3., 3.]])
population = jt.var(x, dim=1, keepdims=True)
dx = jt.grad(population.sum(), x)
assert population.sync().location() == "cpu"
assert list(population.shape) == [2, 1] and population.tolist() == [[4.], [0.]]
assert dx.tolist() == [[-2., 2.], [0., 0.]]
sample = jt.var(x, dim=1, correction=1)
assert list(sample.shape) == [2] and sample.tolist() == [8., 0.]
assert jt.var(x, dim=1, unbiased=True).tolist() == sample.tolist()
```
