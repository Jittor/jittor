# torch.var_mean

`torch.var_mean(input, dim=None, unbiased=None, keepdim=False, correction=None, out=None, **kwargs)`

<!-- implementation -->

Compute [variance](torch-var.en.md) and [mean](torch-mean.en.md) for the same groups. The variance comes first.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | A floating-point or complex tensor. Convert integer observations to floating point first. |
| `dim` | int, sequence of ints, bool or None | `None` | Reduce all elements by default. Supports negative and multiple axes. A boolean in this slot selects the legacy global `unbiased` option. Supplying `unbiased` again raises `TypeError`. |
| `unbiased` | bool or None | `None` | Legacy correction switch. `True` selects `correction=1` and `False` selects `correction=0`. |
| `keepdim` | bool | `False` | Set to `True` to keep reduced axes with length one in both outputs. |
| `correction` | number or None | `None` | Amount to subtract from the group size. Defaults to 1 when neither option is set. Setting both this and `unbiased` to non-None values raises `RuntimeError`. |
| `out` | Pair of tensors or None | `None` | Write to and return the supplied tensors in `(variance, mean)` order. Values are cast to the dtype of each destination. |
| `**kwargs` | Keyword arguments | None supplied | A non-None `keepdims` overrides `keepdim`. Other extra keywords, including `axis` and `dtype`, have no effect. |

## Returns and shapes

Returns `(variance, mean)`. By default both are scalars. With input shape `(B, C, H, W)` and `dim=(2, 3)`, both outputs have shape `(B, C)` or `(B, C, 1, 1)` with `keepdim=True`. Complex input yields a real variance and a potentially complex mean.

The variance divides the sum of squared magnitudes of deviations by `max(0, N - correction)` for a group of size `N`. The mean always uses the full count `N`. For one finite value the default variance is `NaN`, while `correction=0` gives zero.

## Example

Write row-wise sample variances and means to separate buffers. The squared deviations sum to 8 and 2, and the default denominator is 2 for both rows.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[2., 4., 6.], [5., 6., 7.]], device="cpu")
v_out = torch.empty(2, device="cpu")
m_out = torch.empty(2, device="cpu")
v, avg = torch.var_mean(x, dim=1, out=(v_out, m_out))
assert v is v_out and avg is m_out
assert v.sync().location() == avg.sync().location() == "cpu"
assert tuple(v.shape) == tuple(avg.shape) == (2,)
assert v.tolist() == [4.0, 1.0] and avg.tolist() == [4.0, 6.0]
print(v.tolist(), avg.tolist())
```

```text
[4.0, 1.0] [4.0, 6.0]
```
