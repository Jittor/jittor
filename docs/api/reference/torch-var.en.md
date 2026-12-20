# torch.var

`torch.var(input, dim=None, unbiased=None, keepdim=False, keepdims=None, correction=None, axis=None, **kwargs)`

<!-- implementation -->

Compute variance within each group. Sum the squared deviations from the group mean and divide by the corrected count. For a measure in the original units, use [`std`](torch-std.en.md).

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

Returns a tensor of variances. The default result is a scalar. An input of shape `(N, C, H, W)` reduced over `dim=(2, 3)` gives `(N, C)` or `(N, C, 1, 1)` when keeping dimensions. For complex inputs the variance is real and uses squared magnitudes of deviations.

For a group of size `n`, the denominator is `max(0, n - correction)`. The default sample variance divides by `n - 1`. Set `correction=0` for population variance with denominator `n`. A zero denominator gives `NaN` for a zero sum of squares and positive infinity for a positive sum. For the mean as well, use [`var_mean`](torch-var-mean.en.md).

## Example

Compare sample and population variance for the same rows. The first row has mean 2 and deviations −1 and 1. Their squares sum to 2, and the two denominators are 1 and 2.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 3.], [4., 8.]], device="cpu")
sample = torch.var(x, dim=1)
population = torch.var(x, dim=1, correction=0)
assert sample.sync().location() == population.sync().location() == "cpu"
assert tuple(sample.shape) == tuple(population.shape) == (2,)
assert sample.tolist() == [2.0, 8.0]
assert population.tolist() == [1.0, 4.0]
print(sample.tolist(), population.tolist())
```

```text
[2.0, 8.0] [1.0, 4.0]
```
