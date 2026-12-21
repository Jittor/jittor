# jittor.linalg.qr

`jittor.linalg.qr(x, mode='reduced')`

<!-- implementation -->

Factor a matrix as `x = Q @ R`, where `Q` has orthonormal columns and `R` is zero below the main diagonal. For a tall matrix of full column rank, the reduced factors provide an orthonormal basis for the column space, useful for projection or least squares.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Floating-point or native complex matrices of shape `(..., M, N)`. Leading batch axes are preserved. |
| `mode` | str | `'reduced'` | `'reduced'` selects reduced factors, `'complete'` selects full factors and `'r'` computes only `R`. Other values raise `ValueError`. |

## Return value and shapes

Returns a pair `(Q, R)`. Let `K = min(M, N)`. Even when only `R` is needed, unpack the pair with `_, r = jt.linalg.qr(x, mode='r')`.

| Mode | `Q` | `R` |
|---|---|---|
| `'reduced'` | `(..., M, K)` | `(..., K, N)` |
| `'complete'` | `(..., M, M)` | `(..., M, N)` |
| `'r'` | Empty tensor of shape `(0,)` | `(..., K, N)` |

For real inputs, `Q.T @ Q` is the identity. In reduced mode with `M > N`, `Q @ Q.T` projects onto the column space and generally differs from the identity. Use a conjugate transpose for complex matrices. Legacy `nn.ComplexNumber` supports only reduced mode.

## Numerical checks and gradients

Flipping the sign of a column of `Q` and its corresponding row of `R` preserves the product. Check reconstruction error, column orthogonality and zeros below the diagonal without relying on specific signs.

Prefer reduced mode for differentiation. Backpropagation solves against the leading `K × K` triangular block of `R`, so the first `K` input columns should be linearly independent. A nearly singular block can produce large gradients. Mode `'r'` and mode `'complete'` with `M > N` support only the forward pass. Backpropagation raises `RuntimeError` in those cases.

## Example

The columns are orthogonal with lengths 5 and 2. Verify reconstruction and orthogonality for the reduced factors and check the return structure when requesting only `R`.

```python
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
a = jt.array([[3., 0.], [4., 0.], [0., 2.]])
q, r = jt.linalg.qr(a)
assert q.sync().location() == "cpu"
assert list(q.shape) == [3, 2] and list(r.shape) == [2, 2]
np.testing.assert_allclose((q @ r).numpy(), a.numpy(), atol=1e-6)
np.testing.assert_allclose((q.transpose(0, 1) @ q).numpy(), np.eye(2), atol=1e-6)
np.testing.assert_allclose(np.abs(r.numpy()), [[5., 0.], [0., 2.]], atol=1e-6)
empty, r_only = jt.linalg.qr(a, mode="r")
assert empty.numel() == 0
np.testing.assert_allclose(np.abs(r_only.numpy()), np.abs(r.numpy()), atol=1e-6)
```
