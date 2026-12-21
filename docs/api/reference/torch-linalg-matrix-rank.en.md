# torch.linalg.matrix_rank

`torch.linalg.matrix_rank(*args, **kwargs)`

<!-- implementation -->

Estimate numerical rank for one matrix or a batch. Each rank counts singular values strictly above a threshold. The threshold determines whether tiny nonzero directions count toward the rank, especially for nearly dependent data.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Pass `input`, `tol` and `hermitian` in order. |
| `**kwargs` | Keyword arguments | None supplied | Forwarded to native `jittor.linalg.matrix_rank` with the options below. The current interface does not accept `atol`, `rtol` or `out`. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Matrices of shape `(..., m, n)`. Prefer `float32` or `float64`. The first argument accepts `input=` and has the native name `x`. |
| `tol` | float, Tensor or None | `None` | Nonnegative absolute threshold. A scalar applies to all matrices. A tensor must broadcast to the batch shape. Omit to compute a threshold per matrix. |
| `hermitian` | bool | `False` | Defaults to reduced [`SVD`](torch-linalg-svd.en.md). For known real symmetric or complex Hermitian matrices, set to `True` to count eigenvalue magnitudes instead. Nonsquare inputs then raise `ValueError`. |

## Returns and threshold

Returns an integer tensor of shape `input.shape[:-2]`, with one rank between zero and `min(m, n)` per matrix. Use `.item()` for a single matrix. This discrete count has no gradient for training.

The default threshold is `largest singular value * max(m, n) * eps`, where `eps` is machine epsilon for the input precision. Scaling the entire matrix scales the default threshold accordingly. Explicit `tol` sets a fixed absolute threshold. A singular value exactly equal to it is excluded. For a relative threshold, obtain the singular values and compare them with the desired fraction of the largest one.

## Example excluding directions at or below a threshold

The smaller singular values of two diagonal matrices are 0.25 and 0.5. A threshold of 0.25 changes only the first matrix's rank.

```python
from jittor.compat.shim import activate
activate()
import torch

A = torch.tensor([[[2., 0.], [0., 0.25]],
                  [[2., 0.], [0., 0.5]]], device="cpu")
default = torch.linalg.matrix_rank(A)
filtered = torch.linalg.matrix_rank(A, tol=0.25)
assert filtered.sync().location() == "cpu" and tuple(filtered.shape) == (2,)
assert default.tolist() == [2, 2]
assert filtered.tolist() == [1, 2]
print(default.tolist(), filtered.tolist())
```

```text
[2, 2] [1, 2]
```
