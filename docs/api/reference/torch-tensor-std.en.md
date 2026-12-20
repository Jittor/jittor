# torch.Tensor.std

`torch.Tensor.std(input, dim=None, unbiased=None, keepdim=False, keepdims=None, correction=None, axis=None, **kwargs)`

<!-- implementation -->

Compute the standard deviation over all entries or per slice. Standard deviation is the square root of variance and has the same units as the input. The call `x.std(dim=1)` shares its implementation with the top-level `torch.std(x, dim=1)`.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Prefer floating-point or complex input. The method `x.std()` receives `x` automatically. Pass it explicitly for `torch.Tensor.std(x)`. |
| `dim` | int, sequence of ints or None | `None` | Use all elements by default. Accepts negative axes, tuples and lists. |
| `unbiased` | bool or None | `None` | Legacy option. `True` selects correction 1 and `False` selects 0. Cannot be set together with `correction`. |
| `keepdim` | bool | `False` | Retain reduced dimensions with size one when true. |
| `keepdims` | bool or None | `None` | Compatibility spelling. A true value for either this option or `keepdim` retains the dimensions. |
| `correction` | int, float or None | `None` | Amount subtracted from the group size. The effective correction is 1 when both this option and `unbiased` are omitted. |
| `axis` | int, sequence of ints or None | `None` | Overrides `dim` when non-`None`. |
| `**kwargs` | Extra keyword arguments | None supplied | Extra keywords including `out`, `dtype` and `dims` are currently ignored. Pass multiple axes through `dim` and cast the input first to change precision. |

## Returns and correction

For a group of N entries with mean m and correction c, the variance is `sum(abs(x - m)**2) / max(0, N - c)`. This method returns its square root. Zero variance gives zero standard deviation. See [`var`](torch-tensor-var.en.md) for the variance itself. Complex inputs use squared magnitudes of deviations and produce a real tensor.

The default global reduction gives a scalar. For shape `(N, C, H, W)` and `dim=(2, 3)`, each group contains `H * W` elements. The result has shape `(N, C)` or `(N, C, 1, 1)` with dimensions retained.

- The default denominator is the group size minus one. Use `correction=0` to divide by the full group size. When the count is at most the correction, the denominator is zero and results can be `NaN` or infinite.
- Setting both `unbiased` and `correction` to non-`None` values raises `RuntimeError`. The first positional argument denotes the dimension. Use `correction=` to specify the correction explicitly.

Native [`jittor.Var.std`](var-std.en.md) uses a fixed denominator of N minus one. The compatibility method also accepts a numeric correction.

## Example checking a constant row

With the full group size as denominator the first row has standard deviation 2. The constant second row has standard deviation zero.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 5.], [4., 4.]], device="cpu")
spread = x.std(dim=1, correction=0, keepdim=True)
assert spread.sync().location() == "cpu" and tuple(spread.shape) == (2, 1)
assert spread.tolist() == [[2.], [0.]]
assert x.std(dim=1, unbiased=False).tolist() == [2., 0.]
print(spread.tolist())
```

```text
[[2.0], [0.0]]
```
