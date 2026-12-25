# torch.nn.BatchNorm2d

`class torch.nn.BatchNorm2d(num_features, eps=1e-05, momentum=0.1, affine=True, is_train=True, sync=True, track_running_stats=True, device=None, dtype=None)`

<!-- implementation -->

Normalize a batch of two-dimensional feature maps channel by channel. For an input of shape `(N, C, H, W)`, each channel uses statistics over the batch, height and width axes. Training can also learn a separate scale and shift per channel.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `num_features` | int | required | Channel count C, matching input axis 1. |
| `eps` | float | `1e-05` | Small value added to the variance before taking a square root to avoid division by zero. |
| `momentum` | float or None | `0.1` | Weight of the current batch in running updates. Use `None` to average batch statistics equally. |
| `affine` | bool | `True` | Learn length-C scales and biases, initialized to 1 and 0 respectively. |
| `is_train` | bool | `True` | Initial training mode. Switch later with `train()` and `eval()`. |
| `sync` | bool | `True` | The signature shows the native default. The Torch frontend sets this to `False` when omitted. Explicit `True` combines batch statistics across processes when distributed execution is initialized. |
| `track_running_stats` | bool | `True` | Update running statistics during training and use them for evaluation. Disabling it uses current batch statistics in both modes. |
| `device` | str, torch.device or None | `None` | Device for parameters and buffers. Defaults to the current setting. |
| `dtype` | torch.dtype or None | `None` | Dtype for floating-point parameters and statistics. Uses the Torch default floating dtype when omitted. |

## Inputs and output

`layer(x)` returns a floating-point tensor of the same shape. During training each channel uses `m = N*H*W` elements and a variance with denominator m. For m greater than one, the variance is multiplied by `m/(m-1)` before updating `running_var`. Evaluation can therefore differ from training even when only the latest batch is recorded.

Compared with native [BatchNorm](batch-norm.en.md), the Torch frontend defaults to local statistics on each process and saves a scalar `int64` counter `num_batches_tracked` when tracking statistics. Since `is_train` and `sync` precede `track_running_stats`, pass the latter by keyword to avoid positional mistakes.

## Example

Two pixels in one channel have mean 2 and training variance 1. Giving this batch a weight of 1 stores a corrected variance of 2.

```python
from jittor.compat.shim import activate
activate()
import torch

import numpy as np

layer = torch.nn.BatchNorm2d(1, momentum=1.0, affine=False, device="cpu")
x = torch.tensor([[[[1., 3.]]]], device="cpu")
train_y = layer(x)
assert train_y.sync().location() == "cpu" and not layer.sync
np.testing.assert_allclose(train_y.numpy(), [[[[-1., 1.]]]], atol=1e-5)
assert layer.running_mean.tolist() == [2.] and layer.running_var.tolist() == [2.]
layer.eval()
eval_y = layer(x)
np.testing.assert_allclose(eval_y.numpy(), train_y.numpy() / np.sqrt(2.), atol=1e-5)
assert layer.num_batches_tracked.item() == 1
print(layer.running_mean.tolist(), layer.running_var.tolist())
```
