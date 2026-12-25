# jittor.std

`jittor.std(x, dim=None, keepdim=False, keepdims=None)`

<!-- implementation -->

Compute sample standard deviation to measure how far observations spread around their mean. The result has the same units as the original values. The native implementation uses the fixed denominator `N - 1`, where `N` is the number of observations per group.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Observations, preferably floating point. Complex inputs use squared magnitudes of deviations. |
| `dim` | int or None | `None` | Combine all elements by default or specify a single axis. Negative axis indices are supported. |
| `keepdim` | bool | `False` | For a specified axis, set to `True` to retain the reduced axis at length 1. |
| `keepdims` | bool or None | `None` | Overrides `keepdim` when supplied with a non-`None` value. |

## Calculation and return value

Returns a `jt.Var`. For real observations with mean `m`, the result is `sqrt(sum((x - m) ** 2) / (N - 1))`. For input `(B, T, D)`, `dim=1` gives `(B, D)` or `(B, 1, D)` with the axis retained. The current `dim=None` branch returns a global scalar even when axis retention is requested.

## Correction and gradients

- Native `jt.std` has no `unbiased`, `correction` or `dims` argument. For a denominator of `N`, use `jt.var(x, dim=1, correction=0).sqrt()`. Specify `dims` on [var](var.en.md) for variance across multiple axes. The Torch compatibility interface offers a correction option on `torch.std`.
- Provide at least two observations per group. A single observation gives `0/0`. A constant group of at least two observations gives zero standard deviation. The native backward pass returns zero gradients at zero variance.
- For positive standard deviation `s`, the derivative with respect to one real entry is `(x - m) / ((N - 1) * s)`. Handle a zero denominator for constant groups when normalizing.

## Example

The first row has mean 3 and squared deviations totaling 8, giving sample standard deviation 2. The second row is constant with zero gradients.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1., 3., 5.], [4., 4., 4.]])
s = jt.std(x, dim=1, keepdim=True)
dx = jt.grad(s.sum(), x)
assert s.sync().location() == "cpu" and list(s.shape) == [2, 1]
assert s.tolist() == [[2.], [0.]]
assert dx.tolist() == [[-0.5, 0., 0.5], [0., 0., 0.]]
assert jt.var(x, dim=1, correction=1).tolist() == [4., 0.]
```
