# jittor.bmm

`jittor.bmm(a, b)`

<!-- implementation -->

Multiply pairs of matrices in batches. This is useful when each sample has its own transformation or each attention head computes separate scores. A typical product uses `(B, M, K)` and `(B, K, N)`.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `a` | jt.Var | Required | Left matrices of shape `(..., M, K)` with at least one batch axis before the final two axes. |
| `b` | jt.Var | Required | Right matrices of shape `(..., K, N)`. Supply at least three dimensions with compatible batch axes. |

## Return value and batch broadcasting

Returns a `jt.Var` of shape `(..., M, N)`. For matching batch sizes, `out[i]` equals `a[i] @ b[i]`. Either operand having two or fewer axes raises `jt.JittorShapeError`.

Native `bmm` checks the minimum rank before calling [matmul](matmul.en.md), allowing multiple batch axes and batch broadcasting. For example, `(B, H, M, K)` times `(1, H, K, N)` yields `(B, H, M, N)`. If the model requires exact batch pairing, compare `a.shape[:-2]` and `b.shape[:-2]` before calling.

## Gradients and example

Without broadcasting each matrix receives gradients only from its corresponding output. A matrix reused across batches accumulates their gradients. Here each sample has its own two-element column vector. For the sum of the outputs, each row of the left gradient equals the transposed vector for that sample.

```python
import jittor as jt

jt.flags.use_cuda = 0
a = jt.array([[[1., 2.], [3., 4.]], [[1., 2.], [3., 4.]]])
b = jt.array([[[1.], [0.]], [[0.], [2.]]])
out = jt.bmm(a, b)
da = jt.grad(out.sum(), a)
assert out.sync().location() == "cpu" and list(out.shape) == [2, 2, 1]
assert out.tolist() == [[[1.], [3.]], [[4.], [8.]]]
assert da.tolist() == [[[1., 0.], [1., 0.]], [[0., 2.], [0., 2.]]]
```
