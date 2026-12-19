# torch.linalg.svd

`torch.linalg.svd(*args, **kwargs)`

<!-- implementation -->

Factor a matrix into left singular vectors, singular values and the conjugate transpose of the right singular vectors. The singular values measure directional scaling. Use them to estimate [numerical rank](torch-linalg-matrix-rank.en.md) or keep the largest values and their associated vectors for a low-rank approximation.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Pass the matrix first. The compatibility layer inserts a `full_matrices` keyword automatically, so using a second positional argument assigns that option twice. |
| `**kwargs` | Keyword arguments | None supplied | Accepts the names below. There is no `out` parameter here. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Floating-point or complex tensor of shape `(..., m, n)`. The first argument accepts `input=` and has the native name `x`. |
| `full_matrices` | bool | `True` | The compatibility layer defaults to complete orthogonal or unitary factors. Use `False` for the reduced decomposition, the default in native [`jittor.linalg.svd`](linalg-svd.en.md). |
| `compute_uv` | bool | `True` | Native extension. Setting this to `False` still computes and returns the vectors. Use `torch.linalg.svdvals(input)` for singular values alone. |
| `driver` | str or None | `None` | The underlying library chooses the algorithm. Supplying a name does not switch the solver. |

## Returns and reconstruction

Returns a named tuple `(U, S, Vh)`. Let `k = min(m, n)`. All leading batch dimensions are preserved.

| Field | Full | Reduced | Meaning |
|---|---|---|---|
| `U` | `(..., m, m)` | `(..., m, k)` | Columns are left singular vectors. |
| `S` | `(..., k)` | `(..., k)` | Nonnegative real singular values in descending order, even for complex input. |
| `Vh` | `(..., n, n)` | `(..., k, n)` | Conjugate transpose of the right singular vector matrix, ready for reconstruction. |

Reconstruct the input from reduced factors with `(U * S.unsqueeze(-2)) @ Vh`. For full factors, first select `U[..., :, :k]` and `Vh[..., :k, :]`. The backward pass also uses only these vectors. Vector signs or complex phases are ambiguous, and repeated singular values allow different bases for their subspace. Compare singular values and reconstruction errors when checking results.

## Example reconstructing a three-by-two matrix

The two orthogonal columns have lengths 3 and 2. The full left factor has three columns and the reduced one keeps two.

```python
from jittor.compat.shim import activate
activate()
import torch

A = torch.tensor([[3., 0.], [0., 0.], [0., 2.]], device="cpu")
full = torch.linalg.svd(A)
U, S, Vh = torch.linalg.svd(A, full_matrices=False)
assert tuple(full.U.shape) == (3, 3) and tuple(U.shape) == (3, 2)
assert tuple(Vh.shape) == (2, 2) and S.tolist() == [3., 2.]
rebuilt = (U * S.unsqueeze(-2)) @ Vh
assert rebuilt.sync().location() == "cpu"
assert (rebuilt - A).abs().max().item() < 1e-5
print(S.tolist())
```

```text
[3.0, 2.0]
```
