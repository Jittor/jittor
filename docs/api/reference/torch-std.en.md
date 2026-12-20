# torch.std

`torch.std(input, dim=None, unbiased=None, keepdim=False, keepdims=None, correction=None, axis=None, **kwargs)`

<!-- implementation -->

Compute the standard deviation, the nonnegative square root of the [variance](torch-var.en.md). It measures spread in the same units as the observations.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | A floating-point or complex tensor. Convert integer observations to floating point first. |
| `dim` | int, sequence of ints or None | `None` | Reduce all elements by default. Negative indices and tuples or lists of distinct axes are supported. |
| `unbiased` | bool or None | `None` | Legacy switch. `True` selects `correction=1` and `False` selects `correction=0`. |
| `keepdim` | bool | `False` | Set to `True` to retain the reduced axes with length one. |
| `keepdims` | bool or None | `None` | Alias for `keepdim`. A true value for either option keeps the reduced axes. |
| `correction` | number or None | `None` | Amount to subtract from each group size. Defaults to 1 when both correction options are omitted. Setting both this and `unbiased` to non-None values raises `RuntimeError`. |
| `axis` | int, sequence of ints or None | `None` | Alias for `dim`. A non-None value takes precedence over `dim`. |
| `**kwargs` | Keyword arguments | None supplied | Other keywords are ignored. Passing `dtype` does not change the computation type and `out` is not written. |

## Returns and shapes

Returns a tensor of standard deviations. For shape `(B, T, D)`, reducing `dim=1` gives `(B, D)` or `(B, 1, D)` with `keepdim=True`. The default reduction over all elements returns a scalar. Complex inputs use squared magnitudes of deviations from the mean and yield real values.

For a group of size `N`, divide the sum of squared deviations by `max(0, N - correction)` and take the square root. A singleton group gives `NaN` under the default correction. If the single value is the entire population, `correction=0` gives zero. Use [`std_mean`](torch-std-mean.en.md) to obtain the mean as well.

## Example

Compute sample standard deviations by row. The squared deviations sum to 2 and 8. Dividing each by `3 - 1 = 2` and taking square roots gives 1 and 2.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 2., 3.], [2., 4., 6.]], device="cpu")
spread = torch.std(x, dim=-1, keepdim=True)
assert spread.sync().location() == "cpu"
assert tuple(spread.shape) == (2, 1)
assert spread.tolist() == [[1.0], [2.0]]
print(spread.tolist())
```

```text
[[1.0], [2.0]]
```
