# jittor.nn.BatchNorm

`class jittor.nn.BatchNorm(num_features, eps=1e-05, momentum=0.1, affine=True, is_train=True, sync=True, track_running_stats=True, device=None, dtype=None)`

<!-- implementation -->

Normalize each channel separately. Use `nn.BatchNorm(C)` for a convolution output of shape `(N, C, H, W)`. During training, all pixels across all images in a channel share a mean and variance. By default, evaluation uses statistics collected during training, so the other images in the batch do not affect an image's result.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `num_features` | int | Required | Channel count `C`. Must equal `x.shape[1]`. |
| `eps` | float | `1e-05` | Small positive value added to the variance before taking the square root. Prevents division by zero for a constant channel. |
| `momentum` | float or None | `0.1` | Weight of the current batch in the running statistics. `None` gives equal weight to each batch so far. |
| `affine` | bool | `True` | Learn a scale and offset per channel. Disabling this uses the constants `1.0` and `0.0`. |
| `is_train` | bool | `True` | Initial training mode. Use `train()` and `eval()` to switch later. |
| `sync` | bool | `True` | After distributed initialization, combine batch statistics across processes using actual element counts. `False` uses local statistics. |
| `track_running_stats` | bool | `True` | Update running statistics during training and read them during evaluation. When disabled, both modes use the current batch and leave the buffers unchanged. |
| `device` | Device specification or None | `None` | The native constructor ignores this argument. Use `layer.to(device=...)` to move parameters and buffers. |
| `dtype` | Data type or None | `None` | The native constructor ignores this option and initializes floating-point parameters and statistics in FP32. Use `layer.to(dtype=...)` to convert them. |

## Inputs and output

`layer(x) → jt.Var`. Pass a floating-point tensor of shape `(N, C, ...)`. The output has the same shape. For `(N, C)`, statistics are computed down each column. For `(N, C, L)`, each channel contributes `N × L` values. Inputs with fewer than two dimensions or a size on axis 1 different from `num_features` raise `jt.JittorShapeError`. For a sequence in `(N, L, C)` order, swap the last two axes before normalization and swap them back afterwards.

The output per channel is `weight * (x - mean) / sqrt(var + eps) + bias`. With `affine` enabled, `weight` and `bias` are learnable parameters of shape `(C,)`, initialized to ones and zeros respectively.

## Training and evaluation statistics

- Training computes variance as the sum of squared deviations divided by the number `m` of values in each channel. When `m > 1`, the layer multiplies this variance by `m / (m - 1)` before updating `running_var`.
- `running_mean` and `running_var` are buffers of shape `(C,)`, initialized to zeros and ones respectively. Each update takes the form `new = old + a * (batch - old)` with `a = momentum`. For `momentum=None`, batch `k` uses `a = 1 / k`.
- By default, `eval()` makes the layer read both buffers without updating them. Both are saved in `state_dict()`. The batch counter `num_batches_tracked` is saved only when tracking is enabled and `momentum=None`. Switch to evaluation mode explicitly after loading a model for inference.

## Example

The two columns have means 2 and 4 and training variances 1 and 4. Set `momentum=1.0` to keep only this batch in the buffers. The corrected variances are 2 and 8, so the same inputs produce outputs about `1 / sqrt(2)` as large in evaluation.

```python
import numpy as np
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
layer = nn.BatchNorm(2, momentum=1.0, affine=False)
x = jt.array([[1.0, 6.0], [3.0, 2.0]])
y = layer(x).sync()
assert y.location() == "cpu"
assert list(y.shape) == [2, 2]
signs = np.array([[-1.0, 1.0], [1.0, -1.0]])
np.testing.assert_allclose(y.numpy(), signs, atol=1e-5)
assert layer.running_mean.tolist() == [2.0, 4.0]
assert layer.running_var.tolist() == [2.0, 8.0]

layer.eval()
z = layer(x).sync()
np.testing.assert_allclose(z.numpy(), signs / np.sqrt(2), atol=1e-5)
assert layer.num_batches_tracked.item() == 1
print(layer.running_mean.tolist(), layer.running_var.tolist())
```

The example prints the running mean followed by the running variance.

```text
[2.0, 4.0] [2.0, 8.0]
```

For independent normalization of each token's features, see [LayerNorm](layer-norm.en.md). See [Module](module.en.md) for mode changes and state restoration.
