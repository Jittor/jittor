# torch.Tensor.var

`torch.Tensor.var(input, dim=None, unbiased=None, keepdim=False, keepdims=None, correction=None, axis=None, **kwargs)`

<!-- implementation -->

Compute the variance over all entries or per slice. Variance measures squared deviations from the group mean. The call `x.var(dim=1)` shares its implementation with the top-level `torch.var(x, dim=1)`.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Prefer floating-point or complex input. The method `x.var()` receives `x` automatically. Pass it explicitly for `torch.Tensor.var(x)`. |
| `dim` | int, sequence of ints or None | `None` | Use all elements by default. Accepts negative axes, tuples and lists. |
| `unbiased` | bool or None | `None` | Legacy option. `True` selects correction 1 and `False` selects 0. Cannot be set together with `correction`. |
| `keepdim` | bool | `False` | Retain reduced dimensions with size one when true. |
| `keepdims` | bool or None | `None` | Compatibility spelling. A true value for either this option or `keepdim` retains the dimensions. |
| `correction` | int, float or None | `None` | Amount subtracted from the group size. The effective correction is 1 when both this option and `unbiased` are omitted. |
| `axis` | int, sequence of ints or None | `None` | Overrides `dim` when non-`None`. |
| `**kwargs` | Extra keyword arguments | None supplied | Extra keywords including `out`, `dtype` and `dims` are currently ignored. Pass multiple axes through `dim` and cast the input first to change precision. |

## Returns and correction

For a group of N entries with mean m and correction c, the variance is `sum(abs(x - m)**2) / max(0, N - c)`. This method returns the variance directly. For a measure in the original units, see [`std`](torch-tensor-std.en.md). Complex inputs use squared magnitudes of deviations and produce a real tensor.

The default global reduction gives a scalar. For shape `(N, C, H, W)` and `dim=(2, 3)`, each group contains `H * W` elements. The result has shape `(N, C)` or `(N, C, 1, 1)` with dimensions retained.

- The default denominator is the group size minus one. Use `correction=0` to divide by the full group size. When the count is at most the correction, the denominator is zero and results can be `NaN` or infinite.
- Setting both `unbiased` and `correction` to non-`None` values raises `RuntimeError`. The first positional argument denotes the dimension. Use `correction=` to specify the correction explicitly.

Native [`jittor.Var.var`](var-var.en.md) divides by N by default. Use `correction=0` here to reproduce that convention.

## Example comparing denominators

Each row contains two values. The first row has mean 2 and squared deviations summing to 2. The default divides by one and zero correction divides by two.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 3.], [2., 6.]], device="cpu")
sample = x.var(dim=-1)
population = x.var(dim=-1, correction=0)
assert sample.sync().location() == "cpu" and tuple(sample.shape) == (2,)
assert sample.tolist() == [2., 8.]
assert population.tolist() == [1., 4.]
print(sample.tolist(), population.tolist())
```

```text
[2.0, 8.0] [1.0, 4.0]
```
