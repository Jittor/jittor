# torch.linalg.cholesky_ex

`torch.linalg.cholesky_ex(input, *, upper=False, check_errors=False, out=None)`

<!-- implementation -->

Compute Cholesky factors of real symmetric positive-definite or complex Hermitian positive-definite matrices, with one status code per matrix. When processing a batch of covariance matrices, check the status before using each triangular factor.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Floating-point or complex square matrices of shape `(..., n, n)`. Supply symmetric or Hermitian matrices. A nonsquare input raises `RuntimeError`. |
| `upper` | bool | `False` | Keyword only. Read the lower triangle and return a lower triangular factor by default. Set to `True` to use the upper triangle and return an upper triangular factor. |
| `check_errors` | bool | `False` | Keyword only. By default status codes report failures of positive definiteness. With `True`, check the entire batch and raise an exception if any factorization fails. |
| `out` | Pair of tensors or None | `None` | Keyword only. Supply `(factor, status)` buffers. The compatibility layer resizes them if necessary, copies the results and returns fields referencing the buffers. |

## Returns and status codes

Returns a named tuple `(L, info)` with field access and tuple unpacking. Native `jittor.linalg.cholesky_ex` returns a plain pair. The superscript `H` denotes conjugate transpose, equivalent to transpose for real entries.

- `L` has the input shape. By default `input = L @ L.mH`. With `upper=True` the field is still named `L` and holds an upper triangular factor `U` satisfying `input = U.mH @ U`.
- `info` is an `int32` tensor with gradients disabled and shape `input.shape[:-2]`. A single matrix gives a scalar. Zero indicates success. A positive integer `j` gives the order of the first leading principal submatrix that fails the positive-definiteness check, starting at 1.
- Discard factors for unsuccessful entries. Keep `check_errors=False` and inspect individual codes to identify which matrices failed. The check does not verify that the two triangles agree.

## Example identifying a failed matrix in a batch

The first matrix admits a Cholesky factor. The second has a positive top-left entry but a negative determinant of order two, so its status is 2.

```python
from jittor.compat.shim import activate
activate()
import torch

A = torch.tensor([[[4., 2.], [2., 2.]],
                  [[1., 2.], [2., 1.]]], device="cpu")
result = torch.linalg.cholesky_ex(A)
assert result.L.sync().location() == result.info.sync().location() == "cpu"
assert tuple(result.L.shape) == (2, 2, 2)
assert result.info.dtype == torch.int32 and result.info.tolist() == [0, 2]
L = result.L[0]
assert L.tolist() == [[2., 0.], [1., 1.]]
assert (L @ L.T).tolist() == A[0].tolist()
print(result.info.tolist(), L.tolist())
```

```text
[0, 2] [[2.0, 0.0], [1.0, 1.0]]
```
