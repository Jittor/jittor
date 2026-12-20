# jittor.logsumexp

`jittor.logsumexp(x, dim, keepdims=False, keepdim=False)`

<!-- implementation -->

Compute the natural logarithm of the sum of exponentials along selected axes. Use it to normalize class scores or combine log probabilities of mutually exclusive events.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Floating input. Finite class scores need not be probabilities. |
| `dim` | int, tuple, list | Required | One or more reduction axes. Use `-1` for the last axis. To treat all entries as one group, flatten first and reduce along axis zero. |
| `keepdims` | bool | `False` | Keep reduced axes with size one for broadcasting against the input. |
| `keepdim` | bool | `False` | Alternative spelling. Either flag being true retains the axes. |

## Result and numerical stability

Returns a `jt.Var`. Reducing the last axis of `(B, T, C)` gives `(B, T)` by default and `(B, T, 1)` with `keepdims=True`.

For a finite group with maximum m, use the equivalent formula `m + log(sum(exp(x − m)))`. Each exponential is then at most one. To obtain individual log probabilities, `jt.nn.log_softmax` avoids a final subtraction of two potentially large values.

## Example

Each row contains two equal scores. The result should exceed that score by `log(2)`, even for the large negative scores in the second row.

```python
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1000., 1000.], [-1000., -1000.]])
y = jt.logsumexp(x, -1, keepdims=True)
assert y.sync().location() == "cpu" and tuple(y.shape) == (2, 1)
np.testing.assert_allclose(y.numpy(), np.array([[1000.], [-1000.]]) + np.log(2),
                           rtol=0, atol=5e-5)
assert np.isfinite(y.numpy()).all()
print(y.numpy().round(3))
```

Continue with [choosing a classification loss](../../tutorials/choosing_a_loss.en.md).
