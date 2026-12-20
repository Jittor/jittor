# torch.nn.LayerNorm

`class torch.nn.LayerNorm(*args, **kwargs)`

<!-- implementation -->

Normalize a group of trailing axes. On sequences of shape `(B, T, H)`, `torch.nn.LayerNorm(H)` computes statistics over the H features at each position. Other samples and time steps do not influence that position.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `*args` | positional arguments | see below | In order, `normalized_shape`, `eps`, `elementwise_affine`, `bias`, `device` and `dtype`. The normalized shape is required. |
| `**kwargs` | keyword arguments | none | Supply any of those arguments by name if omitted positionally, for example `normalized_shape=4, bias=False`. |

The compatibility layer displays a wrapper signature and forwards arguments to the native [LayerNorm](layer-norm.en.md) constructor.

- `normalized_shape` accepts an integer or a nonempty integer sequence. Use `H` for the last axis or `(T, H)` to normalize all positions and features of each sample together. The specified sizes must match the trailing input axes exactly.
- `eps=1e-5` is added to the variance before the square root. With `elementwise_affine=True`, each position in the normalized region learns a scale and bias. Set `bias=False` to omit only the bias. Disabling the affine transform sets both parameters to `None`.
- `device=None` and `dtype=None` use the current device and Torch default floating dtype. The compatibility layer applies these constructor options to newly created parameters.

## Inputs and output

`layer(x)` returns a tensor of the same shape. Each group subtracts its own mean and divides by `sqrt(var + eps)`, with variance divided by the group size. Optional `weight` and `bias` have shape `normalized_shape`. Training and evaluation both use the current input without accumulating statistics.

## Example

The two rows have different means. Normalizing each row with its own statistics produces nearly equal results.

```python
from jittor.compat.shim import activate
activate()
import torch

import numpy as np

layer = torch.nn.LayerNorm(2, bias=False, device="cpu")
x = torch.tensor([[[1., 3.], [10., 14.]]], device="cpu")
y = layer(x)
assert y.sync().location() == "cpu" and tuple(y.shape) == (1, 2, 2)
assert tuple(layer.weight.shape) == (2,) and layer.bias is None
np.testing.assert_allclose(y.detach().numpy(), [[[-1., 1.], [-1., 1.]]], atol=1e-5)
print(tuple(y.shape))
```
