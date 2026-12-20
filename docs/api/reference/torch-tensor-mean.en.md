# torch.Tensor.mean

`torch.Tensor.mean(*a, **k)`

<!-- implementation -->

Compute the arithmetic mean. Calling `x.mean()` divides the sum of all entries by their count. For ordinary dense tensors [`torch.mean(x)`](torch-mean.en.md) uses the same implementation. The method receives `self` automatically, so pass only reduction options.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*a` | Positional arguments | None supplied | Pass `dim` and optionally `keepdim`. A single `torch.dtype` sets the calculation dtype for a global mean. |
| `**k` | Keyword arguments | None supplied | Use the names below for axes, retained dimensions, calculation dtype and output. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `dim` | int, sequence of ints or None | `None` | Average all entries by default. Negative axes are allowed. The accepted names in decreasing priority order are `dims`, `dim` and `axis`. |
| `keepdim` | bool | `False` | Keep each reduced dimension at its original position with size one. The alias `keepdims` has lower priority. |
| `dtype` | torch.dtype or None | `None` | Convert the input to a floating or complex dtype first. An explicit integer dtype raises `RuntimeError`. |
| `out` | Tensor or None | `None` | Write to and return the given tensor. Its dtype applies when `dtype` is omitted. If both are supplied their dtypes must agree. |

## Returns and denominator

The global mean is a scalar tensor. For selected axes, the denominator is the product of their lengths. For example, `x.mean(dim=(1, 2))` on shape `(B, T, D)` gives `(B,)` with denominator `T * D`. Retaining dimensions with `keepdim=True` gives `(B, 1, 1)`.

Prefer floating inputs or specify a floating `dtype` for integer data. Zero padding counts toward the denominator. To exclude padded positions, use [`sum`](torch-tensor-sum.en.md) over valid entries and divide by their count, handling zero counts separately.

## Example averaging two axes per sample

Each sample holds four integer observations. The retained dimensions allow broadcasting each mean over its sample.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[[1, 2], [3, 4]], [[3, 5], [7, 9]]], device="cpu")
avg = x.mean(dim=(1, 2), keepdim=True, dtype=torch.float32)
assert avg.sync().location() == "cpu" and avg.dtype == torch.float32
assert tuple(avg.shape) == (2, 1, 1)
assert avg.tolist() == [[[2.5]], [[6.]]]
print(avg.tolist())
```

```text
[[[2.5]], [[6.0]]]
```
