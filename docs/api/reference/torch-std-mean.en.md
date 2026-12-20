# torch.std_mean

`torch.std_mean(input, dim=None, unbiased=None, keepdim=False, correction=None, out=None, **kwargs)`

<!-- implementation -->

Compute the [standard deviation](torch-std.en.md) and [arithmetic mean](torch-mean.en.md) of each group. The standard deviation comes first.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | A floating-point or complex tensor. Convert integer observations to floating point first. |
| `dim` | int, sequence of ints, bool or None | `None` | Reduce all elements by default. Supports negative and multiple axes. A boolean in this slot selects the legacy global `unbiased` option. Supplying `unbiased` again raises `TypeError`. |
| `unbiased` | bool or None | `None` | Legacy correction switch. `True` selects `correction=1` and `False` selects `correction=0`. |
| `keepdim` | bool | `False` | Set to `True` to keep reduced axes with length one in both outputs. |
| `correction` | number or None | `None` | Amount to subtract from the group size. Defaults to 1 when neither option is set. Setting both this and `unbiased` to non-None values raises `RuntimeError`. |
| `out` | Pair of tensors or None | `None` | Write to and return the two tensors in `(std, mean)` order. Provide separate buffers with the expected shapes and dtypes. |
| `**kwargs` | Keyword arguments | None supplied | A non-None `keepdims` overrides `keepdim`. Other extra keywords, including `axis` and `dtype`, have no effect. |

## Returns and shapes

Returns `(std, mean)`. For an input of shape `(B, T, D)`, `dim=1` gives two tensors of shape `(B, D)` or `(B, 1, D)` with `keepdim=True`. The default returns two scalars. For complex input the standard deviation is real and the mean can be complex.

For `N` observations, divide the sum of squared magnitudes of deviations by `max(0, N - correction)` and take the square root. The correction affects only the standard deviation. A single finite observation has standard deviation `NaN` under the default correction and a mean equal to the observation.

## Example

Compute the population standard deviation and mean by row. The first two observations are each 2 units from their mean. The second row has no spread.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[2., 6.], [5., 5.]], device="cpu")
spread, avg = torch.std_mean(x, dim=1, correction=0, keepdim=True)
assert spread.sync().location() == avg.sync().location() == "cpu"
assert tuple(spread.shape) == tuple(avg.shape) == (2, 1)
assert spread.tolist() == [[2.0], [0.0]]
assert avg.tolist() == [[4.0], [5.0]]
print(spread.tolist(), avg.tolist())
```

```text
[[2.0], [0.0]] [[4.0], [5.0]]
```
