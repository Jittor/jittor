# torch.matmul

`torch.matmul(*args, **kwargs)`

<!-- implementation -->

Multiply vectors, matrices or batches of matrices. For matrix products each output combines one row of the left operand with one column of the right. Multiple samples can share the same weight matrix.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Pass left and right tensors in order, as in `torch.matmul(x, weight)`. |
| `**kwargs` | Keyword arguments | None supplied | The first operand accepts `input=`. Native [`jittor.matmul`](matmul.en.md) argument names are `a` and `b`. This interface does not support `other=`, `out=` or `dtype=`. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `a` | Tensor | Required | Left operand of rank at least one. Its final dimension has size K. |
| `b` | Tensor | Required | Right operand with vector length K or penultimate matrix dimension K. Prefer the same floating dtype and device as the left operand. |

## Returns and broadcasting

Returns a product tensor. Two vectors produce an inner product. With a single vector operand, the output drops the temporary row or column dimension.

| Left | Right | Output |
|---|---|---|
| `(K,)` | `(K,)` | Scalar |
| `(M, K)` | `(K,)` | `(M,)` |
| `(K,)` | `(K, N)` | `(N,)` |
| `(B, M, K)` | `(K, N)` | `(B, M, N)` |
| `(B, 1, M, K)` | `(T, K, N)` | `(B, T, M, N)` |

Only batch dimensions preceding the matrix axes broadcast. The K dimensions must match exactly. Scalars, mismatched inner dimensions and incompatible batches raise shape errors. For two three-dimensional tensors paired by batch, see [`bmm`](torch-bmm.en.md).

## Example sharing weights across two samples

Each row has two features. The first weight column computes their sum and the second computes their difference.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[[4., 1.]], [[3., 5.]]], device="cpu")
weight = torch.tensor([[1., 1.], [1., -1.]], device="cpu")
y = torch.matmul(x, weight)
assert y.sync().location() == "cpu" and tuple(y.shape) == (2, 1, 2)
assert y.tolist() == [[[5., 3.]], [[8., -2.]]]
print(y.tolist())
```

```text
[[[5.0, 3.0]], [[8.0, -2.0]]]
```
