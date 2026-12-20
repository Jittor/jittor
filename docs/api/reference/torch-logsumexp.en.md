# torch.logsumexp

`torch.logsumexp(input, dim, keepdim=False)`

<!-- implementation -->

Compute the natural logarithm of the sum of exponentials along the specified axes. For finite inputs, shifting by the group maximum `m` gives `m + log(sum(exp(x - m)))`, avoiding overflow from exponentiating large positive values directly.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Typically a real floating-point tensor. Boolean and integer inputs are converted to the current default floating-point dtype. |
| `dim` | int or sequence of ints | Required | Accepts negative indices and multiple distinct axes. For nonscalar input, the compatibility layer treats an empty sequence as all axes. |
| `keepdim` | bool | `False` | Remove the reduced axes by default. Set to `True` to keep them with length one. |

## Returns and shapes

Returns the sum in log space. For shape `(B, T, D)`, `dim=(1, 2)` gives `(B,)` or `(B, 1, 1)` when keeping dimensions. Reducing all axes without keeping dimensions gives a scalar. A scalar input accepts axis 0 or −1 and stays scalar.

Out-of-range axes raise `IndexError` and repeated axes raise `RuntimeError`. A group of negative infinities returns negative infinity. `NaN` propagates. This interface has no `out` or `dtype` argument. For ordinary addition over axes, use [`sum`](torch-sum.en.md).

## Example

For a row of two equal entries `a`, the result is `a + log(2)`. This identity also holds for `a` equal to 1000.

```python
from jittor.compat.shim import activate
activate()
import torch

import math

x = torch.tensor([[1000., 1000.], [0., 0.]], dtype=torch.float64, device="cpu")
result = torch.logsumexp(x, dim=-1, keepdim=True)
assert result.sync().location() == "cpu" and tuple(result.shape) == (2, 1)
values = result.tolist()
assert math.isclose(values[0][0], 1000. + math.log(2.), abs_tol=1e-10, rel_tol=0.)
assert math.isclose(values[1][0], math.log(2.), abs_tol=1e-10, rel_tol=0.)
print([round(row[0], 5) for row in values])
```

```text
[1000.69315, 0.69315]
```
