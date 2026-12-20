# jittor.linalg.cholesky

`jittor.linalg.cholesky(x)`

<!-- implementation -->

Factor a real symmetric positive definite matrix as `x = L @ L.T`. The lower triangular factor `L` has positive diagonal entries. For complex Hermitian positive definite matrices, the identity is `x = L @ L.H`, where `H` denotes the conjugate transpose. Reuse the factor for systems with the same coefficient matrix by solving two triangular systems.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Positive definite matrices of shape `(..., M, M)`. Prefer `float32` or `float64` for real inputs. Leading axes are batch axes. |

## Return value and use

Returns a lower triangular tensor `L` of the input shape. Each matrix is factored independently. This function accepts only `x`. For an upper factor, use `L.transpose(-2, -1)` for real results and also call `.conj()` for complex results. Transpose only the final two axes of a batch.

To solve `x @ z = b` using a real factor, first solve `L @ y = b` and then `L.T @ z = y`. Pass `upper=False` and `upper=True` respectively to [solve_triangular](linalg-solve-triangular.en.md). Put several right-hand sides in columns of `b` to reuse the factorization.

## Positive definiteness and gradients

- Check symmetry or Hermitian structure first. Factorization may read only one triangle, so a successful return cannot verify the other half.
- A positive semidefinite matrix may have zero eigenvalues and fail to factor. Errors for invalid inputs can surface at synchronization. A real Gram matrix `B @ B.T` requires full row rank of `B` for positive definiteness. Adding a positive diagonal changes the problem, so use this only when the model allows regularization.
- Backpropagation solves triangular systems and symmetrizes the input gradient, using Hermitian symmetry for complex inputs. Near the boundary of positive definiteness, small diagonal entries can lead to large gradients.

## Example

The lower triangular factor is `[[2, 0], [1, 3]]`. Reconstruct the matrix and reuse the factor to recover the column vector `[1, 2]`.

```python
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
a = jt.array([[4., 2.], [2., 10.]])
lower = jt.linalg.cholesky(a).sync()
assert lower.location() == "cpu"
np.testing.assert_allclose(lower.numpy(), [[2., 0.], [1., 3.]], atol=1e-6)
upper = lower.transpose(-2, -1)
np.testing.assert_allclose((lower @ upper).numpy(), a.numpy(), atol=1e-6)

b = jt.array([[8.], [22.]])
y = jt.linalg.solve_triangular(lower, b, upper=False)
z = jt.linalg.solve_triangular(upper, y, upper=True)
np.testing.assert_allclose(z.numpy(), [[1.], [2.]], atol=1e-6)
```
