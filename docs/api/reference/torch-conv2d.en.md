# torch.nn.Conv2d

`class torch.nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros', device=None, dtype=None)`

<!-- implementation -->

Slide a set of learnable two-dimensional kernels over images. Each output channel has its own kernel, with weights shared across spatial positions. Inputs use channels-first order, typically `(N, C, H, W)` for a batch.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `in_channels` | int | required | Positive input channel count matching C. |
| `out_channels` | int | required | Positive output channel count, equal to the number of filters. |
| `kernel_size` | int or pair | required | Kernel height and width. One positive integer gives a square. |
| `stride` | int or pair | `1` | Positive steps along height and width. |
| `padding` | int, pair or str | `0` | Nonnegative padding per side. `'valid'` adds none. `'same'` preserves spatial sizes and requires unit stride. |
| `dilation` | int or pair | `1` | Positive spacing between adjacent kernel samples. |
| `groups` | int | `1` | Independent channel groups. Must be a positive divisor of both channel counts. |
| `bias` | bool | `True` | Add one learnable bias per output channel. |
| `padding_mode` | str | `'zeros'` | Boundary handling, one of `'zeros'`, `'reflect'`, `'replicate'` and `'circular'`. |
| `device` | str, torch.device or None | `None` | Parameter device. Defaults to the current setting. |
| `dtype` | torch.dtype or None | `None` | Floating-point parameter dtype. Defaults to the Torch default floating dtype. |

## Inputs and output

`layer(x)` returns a tensor of shape `(N, out_channels, Hout, Wout)`. A single `(C, H, W)` image also omits the batch axis in the result. With numeric padding, input length L, kernel size K, stride S, padding P per side and dilation D give an output length of `(L + 2*P - D*(K-1) - 1) // S + 1`. Apply this to height and width separately. Both must stay positive.

The shape of `weight` is `(out_channels, in_channels // groups, Kh, Kw)`. The bias has length `out_channels`. The compatibility layer uses the native [Conv](conv.en.md) computation and applies Torch device and dtype settings to parameters during construction. Normally match the input dtype and device to the weights.

## Example

Use a two-column kernel to subtract the left pixel from the right. Three pixels in each row yield two differences.

```python
from jittor.compat.shim import activate
activate()
import torch

layer = torch.nn.Conv2d(1, 1, (1, 2), bias=False, device="cpu")
with torch.no_grad():
    layer.weight.copy_(torch.tensor([[[[-1., 1.]]]], device="cpu"))
x = torch.tensor([[[[1., 3., 7.], [4., 3., 1.]]]], device="cpu")
y = layer(x)
assert y.sync().location() == "cpu"
assert tuple(y.shape) == (1, 1, 2, 2)
assert y.detach().tolist() == [[[[2., 4.], [-1., -2.]]]]
print(y.detach().tolist())
```
