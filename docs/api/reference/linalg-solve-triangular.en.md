# jittor.linalg.solve_triangular

`jittor.linalg.solve_triangular(a, b, *, upper, left=True, unitriangular=False)`

<!-- implementation -->

Solve a system using the specified triangle of the coefficient matrix. This is useful with factors from [Cholesky](linalg-cholesky.en.md) or [QR](linalg-qr.en.md). Supply `upper` explicitly. All three options starting with `upper` are keyword-only.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `a` | jt.Var | Required | Coefficient matrices of shape `(..., N, N)`, square on the last two axes. |
| `b` | jt.Var | Required | Right-hand side matrices, `(..., N, K)` for a left solve or `(..., K, N)` for a right solve. At least two dimensions are required. |
| `upper` | bool | Required | `True` selects the upper triangle and `False` the lower. The opposite triangle is ignored. |
| `left` | bool | `True` | `True` solves `A @ X = B` and `False` solves `X @ A = B`. |
| `unitriangular` | bool | `False` | `True` treats every diagonal entry as 1 and ignores stored diagonal values. |

## Return value and shapes

Returns the solution `X` with the final two axes of `b` and the broadcast batch axes of both inputs. The common dtype follows the promotion rules for addition and must be `float32`, `float64`, `complex64` or `complex128`.

Keep a singleton dimension for one right-hand side. Use `b.reshape((N, 1))` on the left or `b.reshape((1, N))` on the right. A one-dimensional `b` raises `RuntimeError`. For a general square matrix, use [solve](linalg-solve.en.md).

## Numerical behavior and gradients

Unless the diagonal is treated as all ones, its entries must be nonzero. Small diagonal entries can amplify rounding errors and gradients. Check residuals against the triangular matrix actually used. The unused triangle and any ignored diagonal receive zero coefficient gradients. With `left=False`, multiplication on the right uses the selected matrix directly, even for complex values.

## Example

Both solves use the upper triangle. The first uses `[[2, 1], [0, 3]]`. The second solves on the right and treats both diagonal entries as 1.

```python
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
a = jt.array([[2., 1.], [99., 3.]])
b = jt.array([[5.], [3.]])
x = jt.linalg.solve_triangular(a, b, upper=True).sync()
assert x.location() == "cpu"
np.testing.assert_allclose(x.numpy(), [[2.], [1.]], atol=1e-6)

row = jt.array([[2., 5.]])
y = jt.linalg.solve_triangular(a, row, upper=True, left=False, unitriangular=True)
assert list(y.shape) == [1, 2]
np.testing.assert_allclose(y.numpy(), [[2., 3.]], atol=1e-6)
unit = jt.array([[1., 1.], [0., 1.]])
np.testing.assert_allclose((y @ unit).numpy(), row.numpy(), atol=1e-6)
```
