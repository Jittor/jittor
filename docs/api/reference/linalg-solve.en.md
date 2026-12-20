# jittor.linalg.solve

`jittor.linalg.solve(a, b)`

<!-- implementation -->

Solve the linear system `A @ X = B` directly from the coefficients and right-hand side. Stack multiple right-hand sides as columns. If the coefficient matrix is triangular, see [solve_triangular](linalg-solve-triangular.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `a` | jt.Var | Required | Invertible square matrices of shape `(..., M, M)` with leading batch axes. |
| `b` | jt.Var | Required | A vector of length `M`, a batch of vectors matching `a.shape[:-1]` exactly, or matrices of shape `(..., M, K)`. Prefer matching floating-point dtypes. |

## Return value and shapes

Returns the solution tensor `X`. The function turns vectors into single-column matrices and broadcasts the batch axes of the inputs. It removes the last axis after solving only for right-hand sides classified as vectors.

| `a` | `b` | Result shape | Interpretation |
|---|---|---|---|
| `(3, 2, 2)` | `(2,)` | `(3, 2)` | One vector shared by three systems |
| `(3, 2, 2)` | `(3, 2)` | `(3, 2)` | A separate vector for each system |
| `(3, 2, 2)` | `(2, 1)` | `(3, 2, 1)` | One shared column, retaining its axis |
| `(3, 2, 2)` | `(1, 2, 4)` | `(3, 2, 4)` | Four shared right-hand sides |

When `a` has shape `(2, 2, 2)`, a `(2, 2)` right-hand side matches the vector batch rule. To share the same two-column matrix across both systems, reshape `b` to `(1, 2, 2)`.

## Numerical behavior and gradients

A singular matrix has no unique solution. An error may surface at synchronization. Near singularity, small input changes can cause large changes in the solution and gradients. Check the residual `A @ X - B`. A small residual alone cannot guarantee an accurate solution for an ill-conditioned system.

For real matrices and incoming gradient `G`, the right-hand side gradient `D` solves `A.T @ D = G`. The coefficient gradient is `-D @ X.T`. Vectors act as single columns and broadcast batch axes accumulate gradients. Complex inputs use conjugate transposes.

## Example

The equations `2x + y = 5` and `x + 3y = 5` have solution `(2, 1)`. Check both vector and column shapes and differentiate the sum of the solution with respect to the right-hand side.

```python
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
a = jt.array([[2., 1.], [1., 3.]])
b = jt.array([5., 5.]).start_grad()
x = jt.linalg.solve(a, b)
db = jt.grad(x.sum(), b)
assert x.sync().location() == "cpu"
assert list(x.shape) == [2]
np.testing.assert_allclose(x.numpy(), [2., 1.], atol=1e-6)
np.testing.assert_allclose(db.numpy(), [0.4, 0.2], atol=1e-6)
column = jt.linalg.solve(a, b.reshape((2, 1)))
assert list(column.shape) == [2, 1]
np.testing.assert_allclose((a @ column).numpy(), [[5.], [5.]], atol=1e-6)
```
