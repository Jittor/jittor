# torch.Tensor.sum

`torch.Tensor.sum(*a, **k)`

<!-- implementation -->

Sum all entries of a tensor or selected dimensions. For dense tensors, `x.sum(dim=1)` uses the same reduction as [`torch.sum(x, dim=1)`](torch-sum.en.md). The method receives `x` automatically as `self`.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*a` | Positional arguments | None supplied | Pass `dim` and optionally `keepdim`, as in `x.sum(-1, True)`. A dtype alone selects the dtype for a global sum. |
| `**k` | Keyword arguments | None supplied | Use the options below for axes, retained dimensions, accumulation dtype and output. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `dim` | int, sequence of ints or None | `None` | Reduce all axes by default. Negative indices count from the end. Aliases are accepted in decreasing priority order `dims`, `dim`, `axis`. |
| `keepdim` | bool | `False` | Keep each reduced dimension with size one. The alias `keepdims` has lower priority. |
| `dtype` | torch.dtype or None | `None` | Cast before summing. Narrower accumulation types may overflow. |
| `out` | Tensor or None | `None` | This method can write to and return a supplied tensor. Its dtype applies by default. A conflicting explicit `dtype` raises `RuntimeError`. |

## Returns and shapes

`x.sum()` returns a scalar tensor. Read it with `.item()`. For input shape `(B, T, D)`, `x.sum(1)` gives `(B, D)` and `x.sum((1, 2), True)` gives `(B, 1, 1)`. Scalar inputs accept axis 0 or -1 and remain scalar.

Without `dtype` or `out`, boolean and common integer inputs are promoted to `torch.int64` before summation. Summing a mask therefore counts true entries. For an arithmetic mean see [`x.mean()`](torch-tensor-mean.en.md).

## Example counting positive entries by column

Keep axis zero so the counts form one row, then check the total with a global sum.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[2., 0., -1.], [4., 3., -2.]], device="cpu")
positive = x > 0
counts = positive.sum(0, True)
assert counts.sync().location() == "cpu" and counts.dtype == torch.int64
assert tuple(counts.shape) == (1, 3) and counts.tolist() == [[2, 1, 0]]
assert positive.sum().item() == 3
print(counts.tolist())
```

```text
[[2, 1, 0]]
```
