# jittor.einsum

`jittor.einsum(equation, *operands)`

<!-- implementation -->

Label axes to describe products, sums and permutations. For instance, `'btd,d->bt'` preserves batch `b` and time `t` while computing weighted sums over features `d`. For an ordinary matrix product, [matmul](matmul.en.md) is shorter.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `equation` | str or jt.Var | Required | Usually a subscript string. Commas separate inputs and `->` introduces the output axes. In the interleaved tensor and subscript form this position holds the first tensor. |
| `*operands` | jt.Var, tuple or list | Depends on the equation | With a string equation, pass tensors separately or in one list or tuple. At least one input tensor is required. |

## Return value and subscripts

Returns a `jt.Var`. Explicit output labels determine the axis order. Labels absent from the output are summed over. An ellipsis `...` represents broadcastable axes. Spell out the output to avoid an implicit sort changing the axis order.

| Equation | Input shapes | Result |
|---|---|---|
| `'ij->ji'` | `(M, N)` | `(N, M)` transpose |
| `'ii->i'` | `(N, N)` | `(N,)` diagonal |
| `'ii->'` | `(N, N)` | Scalar trace |
| `'...ij,...jk->...ik'` | `(..., M, K)` and `(..., K, N)` | `(..., M, N)` batched matrix product |

Repeated labels within one tensor require equal lengths. The same label across operands allows broadcasting of a length-one axis. The alternative form `jt.einsum(x, [0, 1], w, [1], [0])` is equivalent to `jt.einsum('ij,j->i', x, w)`. Integer labels range from 0 to 51.

## Gradients and example

One weight vector is shared over time. Summing all weighted outputs gives a weight gradient that adds corresponding features across batches and time steps. A diagonal expression sends gradients only to the selected diagonal entries.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[[1., 2.], [3., 4.]], [[5., 6.], [7., 8.]]])
w = jt.array([2., 1.])
scores = jt.einsum("btd,d->bt", x, w)
dw = jt.grad(scores.sum(), w)
assert scores.sync().location() == "cpu"
assert scores.tolist() == [[4., 10.], [16., 22.]]
assert dw.tolist() == [16., 20.]
assert jt.einsum("ii->i", scores).tolist() == [4., 22.]
```
