# jittor.matmul

`jittor.matmul(a, b)`

<!-- implementation -->

Compute a dot product, a matrix product or a batched matrix product. The expression `a @ b` also works. Each output entry sums products of corresponding values. Use `a * b` for elementwise multiplication.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `a` | jt.Var | Required | Left operand with at least one axis. Its last axis has length `K` and is summed over. |
| `b` | jt.Var | Required | Right operand. A vector must have length `K`. A matrix or batch of matrices must have length `K` on the second-to-last axis. |

## Return value and shapes

Returns a `jt.Var`. For two matrices, the row count of the left matrix and column count of the right matrix determine the last two output axes. A vector contributes no extra row or column axis.

| `a` | `b` | Output |
|---|---|---|
| `(K,)` | `(K,)` | Scalar `()` |
| `(M, K)` | `(K,)` | `(M,)` |
| `(K,)` | `(B, K, N)` | `(B, N)` |
| `(B, M, K)` | `(K, N)` | `(B, M, N)` |
| `(B, 1, M, K)` | `(H, K, N)` | `(B, H, M, N)` |

Batch axes align from the right. Matching lengths must be equal or one must be 1. The summed lengths must agree exactly. Scalars, mismatched inner lengths and incompatible batch axes raise `jt.JittorShapeError`. Use [bmm](bmm.en.md) to require a batch axis on both operands.

## Gradients and example

For real matrices and output gradient `G`, the input gradients are `G @ b.T` and `a.T @ G`. With batches, transpose the last two axes and sum gradients over broadcast batch axes. Here two samples share a column of weights. The gradient of the output sum with respect to the weights equals the column sums of the input.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1., 2.], [3., 4.]])
w = jt.array([[2.], [-1.]])
y = jt.matmul(x, w)
dw = jt.grad(y.sum(), w)
assert y.sync().location() == "cpu"
assert y.tolist() == [[0.], [2.]]
assert dw.tolist() == [[4.], [6.]]
assert jt.matmul(x, w.reshape(-1)).tolist() == [0., 2.]
```
