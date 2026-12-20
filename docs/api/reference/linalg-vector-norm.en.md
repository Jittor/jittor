# jittor.linalg.vector_norm

`jittor.linalg.vector_norm(x, ord=2, dim=None, keepdim=False)`

<!-- implementation -->

Treat elements along the specified axes as a vector and compute its length, absolute sum or another order. For features of shape `(N, D)`, use `dim=-1` to measure each row. Omitting `dim` flattens the entire tensor into one vector and computes a single value.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Input tensor. Prefer floating-point values for lengths. |
| `ord` | int or float | `2` | Order of the norm. Defaults to Euclidean length. Other choices include `0`, `1`, other finite orders, `float('inf')` and `float('-inf')`. |
| `dim` | int, tuple of ints or None | `None` | One axis or several axes to reduce jointly. Negative indices count from the end. The default reduces all elements. |
| `keepdim` | bool | `False` | `True` keeps reduced axes at size 1 for broadcasting the result back to the input. |

## Return value and orders

Returns a `jt.Var` with the reduced axes removed by default. For `x` of shape `(B, C, H, W)`, `dim=(2, 3)` produces `(B, C)` and adding `keepdim=True` produces `(B, C, 1, 1)`. With `dim=None, keepdim=True`, each axis of a nonscalar input is retained at size 1.

| `ord` | Result per vector |
|---|---|
| `2` | Square root of the sum of squared magnitudes |
| `1` | Sum of absolute values |
| `0` | Count of nonzero elements |
| `float('inf')` or `float('-inf')` | Maximum or minimum absolute value |
| Other finite nonzero `p` | `sum(abs(x) ** p) ** (1 / p)` |

For a matrix the default gives the Euclidean length of all entries, also called the Frobenius norm. To compute the largest singular value, use `jt.linalg.matrix_norm(x, ord=2)`.

## Numerical behavior and gradients

For a nonzero real vector, the gradient of its Euclidean norm is `x / norm`. At zero there is no unique derivative. A nonzero count is unsuitable as a differentiable training objective. Ties at a maximum or minimum can also make gradients nonunique. Large positive orders can overflow during exponentiation and negative orders raise zero entries to negative powers.

When normalizing, keep axes with `keepdim=True` and give the denominator a positive floor to avoid dividing zero rows by zero. For smooth differentiation at zero, consider a denominator of `sqrt(sum(x * x) + eps)` with positive `eps`. This changes the scaling of very short vectors.

## Example

The row lengths are 5 and 12 and the length of the full tensor is 13. Retaining the last axis makes row normalization a direct division.

```python
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[3., -4.], [0., 12.]])
lengths = jt.linalg.vector_norm(x, dim=-1, keepdim=True).sync()
assert lengths.location() == "cpu"
assert list(lengths.shape) == [2, 1]
np.testing.assert_allclose(lengths.numpy(), [[5.], [12.]], atol=1e-6)
assert abs(jt.linalg.vector_norm(x).item() - 13.) < 1e-6
counts = jt.linalg.vector_norm(x, ord=0, dim=1)
assert counts.tolist() == [2., 1.]
unit = x / jt.maximum(lengths, 1e-8)
np.testing.assert_allclose(unit.numpy(), [[0.6, -0.8], [0., 1.]], atol=1e-6)
```
