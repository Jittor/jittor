# torch.linalg.vector_norm

`torch.linalg.vector_norm(*args, **kwargs)`

<!-- implementation -->

Measure vector lengths over the entire input or selected axes. The input can have any rank. For features of shape `(N, T, D)`, use `dim=-1` for a length per position or `dim=(1, 2)` for a length per sequence.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Pass `input`, `ord`, `dim` and `keepdim` in order. |
| `**kwargs` | Keyword arguments | None supplied | Options are forwarded to native [`jittor.linalg.vector_norm`](linalg-vector-norm.en.md). The current interface does not accept `dtype` or `out`. Cast the input first for higher precision. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Floating-point or complex input. The calculation uses element magnitudes. The first argument accepts `input=` and has the native name `x`. |
| `ord` | int or float | `2` | Order of the norm. Defaults to Euclidean length. |
| `dim` | int, tuple of ints or None | `None` | Flatten the entire input by default. Multiple axes jointly form one vector. Negative axes are allowed. |
| `keepdim` | bool | `False` | Drop the reduced axes by default. Set to `True` to retain them with size one for broadcasting against the input. |

## Returns and orders

Returns a real tensor. For input shape `(N, T, D)`, using `dim=-1, keepdim=True` gives `(N, T, 1)` and `dim=(1, 2)` gives `(N,)`. Omitting `dim` gives one norm, with shape `(1, 1, 1)` when `keepdim=True`.

| `ord` | Result per vector |
|---|---|
| `2` | Square root of the sum of squared magnitudes. Even with two axes, all entries along them contribute to one sum. For the largest singular value of a matrix, use `torch.linalg.matrix_norm(x, ord=2)`. |
| `1` | Sum of magnitudes. |
| `0` | Number of nonzero entries. The general implementation sums a `float32` nonzero mask. |
| `float("inf")`, `float("-inf")` | Maximum and minimum magnitudes, respectively. |
| Other finite nonzero orders `p` | `sum(abs(x)**p)**(1/p)`. For `p < 0`, zero entries can produce intermediate infinities. |

## Example comparing row lengths and overall length

The two rows have Euclidean lengths 5 and 12. Treating both rows as a single vector gives length 13.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[3., -4.], [0., 12.]], device="cpu")
rows = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
whole = torch.linalg.vector_norm(x)
l1 = torch.linalg.vector_norm(x, ord=1, dim=(0, 1))
assert rows.sync().location() == "cpu" and tuple(rows.shape) == (2, 1)
assert rows.tolist() == [[5.], [12.]]
assert whole.item() == 13. and l1.item() == 19.
print(rows.tolist(), whole.item(), l1.item())
```

```text
[[5.0], [12.0]] 13.0 19.0
```
