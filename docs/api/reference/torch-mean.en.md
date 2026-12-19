# torch.mean

`torch.mean(input, *a, **k)`

<!-- implementation -->

Compute the arithmetic mean along one or more axes. Each group sum is divided by its element count. For totals alone, see [`sum`](torch-sum.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Prefer floating-point or complex input. For integer observations specify a floating `dtype`. |
| `*a` | Positional arguments | None supplied | Typically `torch.mean(x, dim, keepdim)`, with one integer axis or a sequence of axes. |
| `**k` | Keyword arguments | None supplied | Use the axis, dtype and output options below. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `dim` | int, tuple of ints or None | `None` | Average all elements by default. Accepts negative axes, tuples and lists. The compatibility layer recognizes aliases with precedence `dims`, `dim`, then `axis`. |
| `keepdim` | bool | `False` | Retain reduced axes with size one. The alias `keepdims` has lower priority. |
| `dtype` | torch.dtype or None | `None` | Cast the input before reduction. An explicit integer dtype raises `RuntimeError`. |
| `out` | Tensor or None | `None` | Write to and return this tensor. Its dtype applies when `dtype` is omitted. An explicit dtype must match `out.dtype`. |

## Returns and shapes

Returns a tensor of averages. For an input of shape `(N, C, H, W)`, `dim=(2, 3)` gives a denominator of `H * W` and result shape `(N, C)`. Using `keepdim=True` gives `(N, C, 1, 1)` for direct subtraction from the input. The default global mean returns a scalar. Scalar inputs accept axis 0 or -1 and remain scalar.

Every element counts toward the denominator, including zero padding. For variable-length sequences, sum the valid entries and divide by the valid count, handling zero counts separately.

## Example subtracting row means

Convert the integer input to floating point before averaging to retain fractional means.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1, 2], [5, 8]], dtype=torch.int32, device="cpu")
avg = torch.mean(x, dim=1, keepdim=True, dtype=torch.float32)
assert avg.sync().location() == "cpu" and tuple(avg.shape) == (2, 1)
assert avg.tolist() == [[1.5], [6.5]]
centered = x.float() - avg
assert centered.tolist() == [[-0.5, 0.5], [-1.5, 1.5]]
print(avg.tolist(), centered.tolist())
```

```text
[[1.5], [6.5]] [[-0.5, 0.5], [-1.5, 1.5]]
```
