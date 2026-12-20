# torch.linalg.solve

`torch.linalg.solve(A, B, *, left=True, out=None)`

<!-- implementation -->

Solve a linear system with an invertible coefficient matrix. By default the coefficient matrix multiplies the unknown on the left in `A @ X = B`. Stack several right-hand sides as columns to solve them together.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `A` | Tensor | Required | Floating-point or complex square matrices of shape `(..., n, n)`. Each matrix must be invertible. |
| `B` | Tensor | Required | A vector or matrix of constants. Match the dtype and device of `A`. Matrix batch dimensions should broadcast with those of `A`. |
| `left` | bool | `True` | Keyword only. Set to `False` to solve `X @ A = B` with a matrix `B`. |
| `out` | Tensor or None | `None` | Keyword only. If supplied, the compatibility layer calls `out.assign(result)` after solving and returns the same object. Match the expected shape, dtype and device. |

## Returns and shapes

Returns a solution tensor `X`. In the output column, `...` denotes the broadcast batch dimensions.

| Equation | `B` | `X` |
|---|---|---|
| `A @ X = B`, one shared vector | `(n,)` | `(..., n)` |
| `A @ X = B`, one vector per matrix | Exactly `A.shape[:-1]` | `(..., n)` |
| `A @ X = B`, one vector per column | `(..., n, k)` | `(..., n, k)` |
| `X @ A = B`, one vector per row | `(..., k, n)` | `(..., k, n)` |

Native [`jittor.linalg.solve`](linalg-solve.en.md) treats a one-dimensional operand or an exact match for `A.shape[:-1]` as a vector right-hand side. If a shared matrix has the same shape as a batch of vectors, add an explicit singleton batch axis to the shared matrix. The right solve transposes the final two axes of each operand, invokes the native solver and transposes the result back. Use `(1, n)` for a single row.

Check the residual by substituting `X` into the equation. A singular matrix can cause the solve to fail. For rectangular or rank-deficient systems, see [`lstsq`](torch-linalg-lstsq.en.md).

## Example solving on both sides

Apply the same nonsymmetric matrix to a column vector and a row vector. The right-hand sides contain the same numbers, but the solutions differ.

```python
from jittor.compat.shim import activate
activate()
import torch

A = torch.tensor([[2., 1.], [0., 2.]], device="cpu")
b = torch.tensor([6., 4.], device="cpu")
column = torch.linalg.solve(A, b)
row = torch.linalg.solve(A, b.reshape(1, 2), left=False)
assert column.sync().location() == row.sync().location() == "cpu"
assert tuple(column.shape) == (2,) and tuple(row.shape) == (1, 2)
assert column.tolist() == [2., 2.]
assert row.tolist() == [[3., 0.5]]
assert (row @ A).tolist() == [[6., 4.]]
print(column.tolist(), row.tolist())
```

```text
[2.0, 2.0] [[3.0, 0.5]]
```
