# jittor.linalg.svd

`jittor.linalg.svd(x, full_matrices=False, *, compute_uv=True, driver=None)`

<!-- implementation -->

Compute a singular value decomposition. Singular values appear in descending order and can help estimate numerical rank or choose a low-rank approximation. Native Jittor defaults to the reduced form `x = U @ diag(S) @ Vh`. The last factor `Vh` is already the conjugate transpose of the right singular vector matrix.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Floating-point or native complex matrices of shape `(..., M, N)`. Each matrix in the batch is factored independently. |
| `full_matrices` | bool | `False` | Keep `K = min(M, N)` singular vectors on each side by default. `True` completes both orthonormal bases. |
| `compute_uv` | bool | `True` | Keyword-only. The implementation reports `False` as ignored and still computes and returns `U` and `Vh`. Use `jt.linalg.svdvals(x)` to read just the singular values. |
| `driver` | str or None | `None` | Keyword-only. Non-`None` values are reported as ignored. This option cannot select a decomposition algorithm. |

## Return value and reconstruction

Returns a named tuple. Unpack it with `u, s, vh = jt.linalg.svd(x)` or access `.U`, `.S` and `.Vh`. Singular values are real and nonnegative. Legacy `nn.ComplexNumber` returns only the reduced form.

| `full_matrices` | `U` | `S` | `Vh` |
|---|---|---|---|
| `False` | `(..., M, K)` | `(..., K)` | `(..., K, N)` |
| `True` | `(..., M, M)` | `(..., K)` | `(..., N, N)` |

In reduced mode, reconstruct a batch with `(u * s.unsqueeze(-2)) @ vh`. Scaling columns avoids forming a diagonal matrix. For full factors, first take `u[..., :, :K]` and `vh[..., :K, :]`. To approximate with rank at most `r`, keep only the first `r` components of both factors and use `s[..., :r]`.

## Uniqueness and gradients

Corresponding left and right singular vectors can change signs together, or phases for complex inputs. Repeated singular values admit different orthonormal bases for the same subspace. Check reconstruction or compare subspaces to avoid depending on a particular basis.

Backpropagation through full factors uses gradients from the first `K` vectors and ignores extra columns or rows. Close singular values can produce large gradients for losses involving individual vectors. The implementation uses reconstruction and orthogonality errors to estimate the smallest resolvable gap and suppresses reciprocal terms for unresolved gaps or near-zero singular values. A finite gradient cannot establish a unique derivative for a choice of basis.

## Example

The columns are orthogonal with lengths 3 and 2. Check the singular values and reconstruction, then keep the largest singular value to form a rank-one approximation.

```python
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
a = jt.array([[0., 2.], [3., 0.], [0., 0.]])
result = jt.linalg.svd(a)
u, s, vh = result
assert result.S.sync().location() == "cpu"
assert list(u.shape) == [3, 2] and list(vh.shape) == [2, 2]
np.testing.assert_allclose(s.numpy(), [3., 2.], atol=1e-6)
rebuilt = (u * s.unsqueeze(-2)) @ vh
np.testing.assert_allclose(rebuilt.numpy(), a.numpy(), atol=1e-6)
rank_one = (u[:, :1] * s[:1]) @ vh[:1, :]
np.testing.assert_allclose(rank_one.numpy(), [[0., 0.], [3., 0.], [0., 0.]], atol=1e-6)
```
