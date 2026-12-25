# jittor.nn.LayerNorm

`class jittor.nn.LayerNorm(normalized_shape, eps: float = 1e-05, elementwise_affine: bool = True, bias: bool = True, device=None, dtype=None) -> None`

<!-- implementation -->

Normalize over one or more trailing dimensions of the input. For text features of shape `(batch, tokens, features)`, `nn.LayerNorm(features)` computes the mean and variance of each token independently. Changing other tokens in the sentence leaves that token's result unchanged.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `normalized_shape` | int or sequence of ints | Required | Sizes of the trailing dimensions to normalize together. An integer `D` is equivalent to `(D,)`. |
| `eps` | float | `1e-05` | Small positive number added to the variance before taking the square root to prevent division by zero. |
| `elementwise_affine` | bool | `True` | Learn a scale and optional offset for each position in the normalized region. When disabled, `weight` and `bias` are both `None`. |
| `bias` | bool | `True` | Learn an offset when the affine transform is enabled. Set to `False` to learn only the scale. |
| `device` | Device specification or None | `None` | The native constructor ignores this argument. Use `layer.to(device=...)` to move the parameters. |
| `dtype` | Data type or None | `None` | The native constructor ignores this argument and initializes parameters in FP32. Use `layer.to(dtype=...)` to convert them. |

The `-> None` annotation belongs to the initializer. Calling `nn.LayerNorm(...)` creates a reusable layer.

## Inputs and output

`layer(x) → jt.Var`. The input `x` is a floating-point tensor. The output has the same shape. For an input of shape `(N, L, D)`, the choice of trailing dimensions determines which values share statistics.

| Constructor | Values sharing a mean and variance | Default parameter shape |
|---|---|---|
| `nn.LayerNorm(D)` | The `D` features of one token, independently for each token | `(D,)` |
| `nn.LayerNorm((L, D))` | All `L × D` values in one sample, independently for each sample | `(L, D)` |

For each group, compute the average `mean` and mean squared deviation `var`, then `z = (x - mean) / sqrt(var + eps)`. The optional affine transform gives `z * weight + bias`, omitting the addition when bias is disabled. All groups share the same parameters. `reset_parameters()` restores existing weights to ones and offsets to zeros.

Training and evaluation both use statistics from the current input. The layer keeps no running mean or variance. For per-channel statistics across samples, see [BatchNorm](batch-norm.en.md).

## Example

The first two tokens differ by a constant shift, so subtracting their respective means gives identical values. The third token has two equal features, both of which normalize to zero.

```python
import numpy as np
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
layer = nn.LayerNorm(2, bias=False)
x = jt.array([[[1.0, 3.0], [11.0, 13.0], [5.0, 5.0]]])
y = layer(x).sync()
assert y.location() == "cpu"
assert list(y.shape) == [1, 3, 2]
assert list(layer.weight.shape) == [2] and layer.bias is None
expected = [[[-1.0, 1.0], [-1.0, 1.0], [0.0, 0.0]]]
np.testing.assert_allclose(y.numpy(), expected, atol=1e-5)
layer.eval()
np.testing.assert_allclose(layer(x).numpy(), expected, atol=1e-5)
print(y.numpy().round(3).tolist())
```

The example rounds the output to three decimal places.

```text
[[[-1.0, 1.0], [-1.0, 1.0], [0.0, 0.0]]]
```

## Shape mismatches

`normalized_shape` must be nonempty, have at most as many dimensions as the input, and match the trailing dimensions individually. A mismatch raises `ValueError` during the forward pass. For an input of shape `(2, 3, 4)`, `(3, 4)` works. Passing `12` requires a last dimension of exactly 12. To allow different sequence lengths, pass just the feature count `4`.
