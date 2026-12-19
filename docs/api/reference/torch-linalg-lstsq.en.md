# torch.linalg.lstsq

`torch.linalg.lstsq(A, B, rcond=None, *, driver=None)`

<!-- implementation -->

Find a least-squares solution to `A @ X = B` by minimizing the sum of squared residual magnitudes for each column. This is useful when fitting more equations than unknowns. For an invertible square system, see [`solve`](torch-linalg-solve.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `A` | Tensor | Required | Coefficient matrix of shape `(..., m, n)` with dtype `float32`, `float64`, `complex64` or `complex128`. |
| `B` | Tensor | Required | Shape `(..., m)` or `(..., m, k)` with the same dtype and device as `A`. Each column gives one right-hand side. Prefer matching batch dimensions. |
| `rcond` | float or None | `None` | Relative cutoff for effective rank. Defaults to `max(m, n) * eps`, where `eps` is machine epsilon for the corresponding real dtype. Negative values select `eps`. Ignored by `'gels'`. |
| `driver` | str or None | `None` | Keyword only. CPU defaults to `'gelsy'` and also accepts `'gels'`, `'gelsd'` and `'gelss'`. CUDA accepts only `'gels'`. Unsupported choices raise `RuntimeError`. |

## Returns and shapes

Returns a named tuple `(solution, residuals, rank, singular_values)`. Unavailable diagnostics are empty tensors of shape `(0,)`. Empty residuals give no indication of the actual fitting error.

| Field | Meaning when populated |
|---|---|
| `solution` | Shape `(..., n, k)` for a matrix or `(..., n)` for a vector right-hand side. The compatibility layer treats `B` as a vector when `B.ndim == A.ndim - 1`. |
| `residuals` | Sum of squared residual magnitudes per column, shape `(..., k)`. A vector right-hand side retains a trailing size-one axis here. |
| `rank` | Effective rank per coefficient matrix, an `int64` tensor of shape `A.shape[:-2]`. One matrix gives a scalar. |
| `singular_values` | Descending singular values of shape `(..., min(m, n))`. |

## Algorithms and diagnostics

- `'gels'` assumes full rank and uses QR and a triangular solve. For a wide matrix it factors the conjugate transpose to find a minimum-norm solution. Rank and singular values are empty. Residuals are available only for `m > n`.
- The other three choices all use reduced [`SVD`](torch-linalg-svd.en.md) in the compatibility layer. Only singular values strictly greater than `rcond * largest singular value` contribute reciprocals. All three return the effective rank. With `'gelsy'` both residuals and singular values are empty.
- `'gelsd'` and `'gelss'` return singular values. They report residuals only for `m > n` when every matrix in the batch has full column rank. Otherwise compute the error from `B - A @ X`.

## Example with an observation that cannot be fitted

The zero coefficients in the third row force its prediction to zero. The observed value is 3, so this row alone contributes 9 to the squared residual sum.

```python
from jittor.compat.shim import activate
activate()
import torch

A = torch.tensor([[1., 0.], [0., 2.], [0., 0.]], device="cpu")
B = torch.tensor([[1.], [4.], [3.]], device="cpu")
fit = torch.linalg.lstsq(A, B, driver="gelsd")
assert fit.solution.sync().location() == "cpu"
assert tuple(fit.solution.shape) == (2, 1)
assert fit.rank.item() == 2 and tuple(fit.residuals.shape) == (1,)
assert abs(fit.residuals.item() - 9.) < 1e-5
assert fit.singular_values.tolist() == [2., 1.]
assert fit.solution.tolist() == [[1.], [2.]]
print(fit.solution.tolist(), fit.residuals.tolist())
```

```text
[[1.0], [2.0]] [9.0]
```
