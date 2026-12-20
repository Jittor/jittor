# torch.sum

`torch.sum(input, *a, **k)`

<!-- implementation -->

Add tensor elements along selected axes. Omitting the axes sums every element. Summing a boolean mask counts how many positions satisfy a condition.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Numeric or boolean tensor to sum. |
| `*a` | Positional arguments | None supplied | Typically `dim` followed by `keepdim`, as in `torch.sum(x, 1, True)`. |
| `**k` | Keyword arguments | None supplied | Select axes, retained dimensions, accumulation dtype and output using the names below. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `dim` | int, tuple of ints or None | `None` | Sum all elements by default. Negative axes, tuples and lists are supported. Aliases are accepted with precedence `dims`, `dim`, then `axis`. |
| `keepdim` | bool | `False` | Keep each reduced dimension with size one. The alias `keepdims` has lower priority. |
| `dtype` | torch.dtype or None | `None` | Cast the input before summing. A narrower integer dtype can overflow. |
| `out` | Tensor or None | `None` | Write to and return this tensor. Its dtype applies when `dtype` is omitted. A conflicting explicit dtype raises `RuntimeError`. |

## Returns and dtype

Returns a tensor of group sums. For input shape `(B, T, D)`, `dim=1` gives `(B, D)`, while `dim=(1, 2), keepdim=True` gives `(B, 1, 1)`. Omit both axes and `keepdim` for a scalar tensor whose value is available through `.item()`. Scalar inputs accept axis 0 or -1 and remain scalar.

With both `dtype` and `out` omitted, the compatibility layer promotes boolean and common integer inputs to `torch.int64` before summing. Floating-point inputs usually retain their dtype. To divide each sum by the group size, see [`mean`](torch-mean.en.md).

## Example counting valid positions in each record

Count each row, then count over both axes. Retaining the axes simplifies subsequent broadcasting.

```python
from jittor.compat.shim import activate
activate()
import torch

valid = torch.tensor([[True, False, True], [False, False, True]], device="cpu")
rows = torch.sum(valid, dim=1, keepdim=True)
total = torch.sum(valid, dim=(0, 1), keepdim=True)
assert rows.sync().location() == "cpu" and rows.dtype == torch.int64
assert tuple(rows.shape) == (2, 1) and rows.tolist() == [[2], [1]]
assert tuple(total.shape) == (1, 1) and total.item() == 3
print(rows.tolist(), total.item())
```

```text
[[2], [1]] 3
```
