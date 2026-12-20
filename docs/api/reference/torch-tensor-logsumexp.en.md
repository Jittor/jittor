# torch.Tensor.logsumexp

`torch.Tensor.logsumexp(input, dim, keepdim=False)`

<!-- implementation -->

Sum weights in log space. Given log weights `x`, compute `log(sum(exp(x)))`, often used as a normalization constant. The method follows the same axis and dtype rules as [`torch.logsumexp`](torch-logsumexp.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Supplied automatically by `x` in `x.logsumexp(dim)`. Pass it explicitly for `torch.Tensor.logsumexp(x, dim)`. Prefer real floating-point input. |
| `dim` | int or sequence of ints | Required | Select one or more axes, including negative axes. An empty tuple `()` selects all axes for nonscalar input. |
| `keepdim` | bool | `False` | Remove reduced axes by default. Set to `True` to keep them with size one for broadcasting against the input. |

## Returns and numerical stability

Returns a tensor of log sums. With input shape `(B, H, W)`, `dim=(1, 2)` gives `(B,)` or `(B, 1, 1)` with retained dimensions. Reducing all axes without retaining dimensions gives a scalar. Invalid axes raise `IndexError` and repeated axes raise `RuntimeError`.

For finite inputs, let m be the group maximum. Subtracting m makes zero the largest exponent argument. Evaluating `m + log(sum(exp(x - m)))` then recovers the result. This can yield a finite log sum even when direct exponentiation would overflow. A group of negative infinities gives negative infinity.

Integer and boolean inputs are converted to the current default floating dtype. Inputs of type `float16` or `bfloat16` keep their respective result dtype. There are no `dtype` or `out` options. Call `.double()` on the input first for higher precision.

## Example normalizing large scores

Each group contains four equal log weights. Keep both spatial axes, subtract the group log sum and exponentiate. Each normalized weight should be close to 0.25.

```python
from jittor.compat.shim import activate
activate()
import torch

import math

x = torch.tensor([[[1000., 1000.], [1000., 1000.]]], dtype=torch.float64, device="cpu")
normalizer = x.logsumexp(dim=(1, 2), keepdim=True)
assert normalizer.sync().location() == "cpu" and tuple(normalizer.shape) == (1, 1, 1)
assert abs(normalizer.item() - (1000. + math.log(4.))) < 1e-8
weights = (x - normalizer).exp()
assert tuple(weights.shape) == (1, 2, 2)
assert (weights - 0.25).abs().max().item() < 1e-8
print(round(weights.sum().item(), 6))
```

```text
1.0
```
