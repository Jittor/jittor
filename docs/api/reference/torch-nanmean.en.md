# torch.nanmean

`torch.nanmean(input, dim=None, keepdim=False, **kwargs)`

<!-- implementation -->

Compute the arithmetic mean while ignoring `NaN` values. Only non-NaN entries contribute to the sum and count. Zero is a valid observation. Use [`mean`](torch-mean.en.md) to include every entry.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Use real floating-point data. For integer observations, cast to floating point first or specify a floating `dtype`. |
| `dim` | int, sequence of ints or None | `None` | Reduce over all elements by default. Accepts a single axis, negative indices or multiple axes. |
| `keepdim` | bool | `False` | Retain reduced axes with length one when set to `True`. |
| `**kwargs` | Keyword arguments | None supplied | The implementation reads `dtype` as described below. It ignores `out`, so use the returned tensor. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `dtype` | torch.dtype or None | `None` | Output dtype, defaulting to the input dtype. For `float16` and `bfloat16` outputs, the computation uses `float32` before conversion back to the requested dtype. |

## Returns and shapes

Returns a tensor of means over the non-NaN entries. For shape `(B, T)`, `dim=1` gives `(B,)` or `(B, 1)` with `keepdim=True`. The default global reduction returns a scalar.

A floating-point group containing only `NaN` values has a count of zero and returns `NaN`. Positive and negative infinities are included. If both occur in the same group, their sum also produces `NaN`.

## Example

The first row gives `(1 + 5) / 2`. Zero counts in the second row, giving `(0 + 4 + 8) / 3`. The third row has no valid observations.

```python
from jittor.compat.shim import activate
activate()
import torch

import math

nan = float("nan")
x = torch.tensor([[1., nan, 5.], [0., 4., 8.], [nan, nan, nan]], device="cpu")
avg = torch.nanmean(x, dim=1, dtype=torch.float64)
assert avg.sync().location() == "cpu" and avg.dtype == torch.float64
assert tuple(avg.shape) == (3,)
values = avg.tolist()
assert values[:2] == [3.0, 4.0] and math.isnan(values[2])
print(values)
```

```text
[3.0, 4.0, nan]
```
