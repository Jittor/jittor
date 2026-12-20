# jittor.nn.Conv

`class jittor.nn.Conv(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros', device=None, dtype=None)`

<!-- implementation -->

Slide learned two-dimensional filters over images or feature maps to extract local features. `nn.Conv2d` is an alias of `nn.Conv`. To extract 16 features from RGB images and keep the spatial dimensions, use `nn.Conv(3, 16, 3, padding=1)`.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `in_channels` | int | required | Positive number of input channels. Must match the length of the channel axis. |
| `out_channels` | int | required | Positive number of output channels. Each gets its own filter. |
| `kernel_size` | int or pair of ints | required | Positive kernel height and width. A single integer specifies a square. |
| `stride` | int or pair of ints | `1` | Positive step along height and width. A larger stride samples fewer windows. |
| `padding` | int, pair of ints or str | `0` | Nonnegative padding per side. `(1, 2)` adds one row at both top and bottom and two columns on each side. Also accepts `'valid'` and `'same'`. |
| `dilation` | int or pair of ints | `1` | Positive spacing between adjacent kernel samples. A spacing of two skips one input position between samples. |
| `groups` | int | `1` | Positive group count that must divide both channel counts. Each group operates independently. |
| `bias` | bool | `True` | Learn one offset per output channel shared across spatial positions. When disabled, `layer.bias` is `None`. |
| `padding_mode` | str | `'zeros'` | Choose zero filling (`'zeros'`), reflection (`'reflect'`), edge replication (`'replicate'`) or wrapping (`'circular'`). |
| `device` | device identifier or None | `None` | Accepted for compatibility. The native constructor uses the current device context and ignores this argument. |
| `dtype` | dtype or None | `None` | Accepted for compatibility. The native constructor initializes parameters with `"float"` and ignores this argument. |

## Inputs and output

`layer(x) → jt.Var`. A batch of shape `(N, C_in, H, W)` produces `(N, C_out, H_out, W_out)`. A single image of shape `(C_in, H, W)` produces `(C_out, H_out, W_out)`. For `(N, H, W, C)` data, first reorder the axes with `x.transpose(0, 3, 1, 2)`.

For each spatial axis, let `L` be the input length, `K` the kernel size, `D` the dilation, `S` the stride and `A` and `B` the padding before and after. The kernel spans `E = D * (K - 1) + 1` positions. The output length counts complete windows, giving `floor((L + A + B - E) / S) + 1`. A padded input too small for one window raises a shape error.

- `'valid'` adds no padding.
- `'same'` requires both strides to be one. The total padding is `E - 1`. If odd, the extra position goes at the bottom or right.

## How channels interact

Each output value sums the products of the sampled inputs and their corresponding weights, plus an optional bias. The kernel follows its stored order without flipping. The `weight` shape is `(C_out, C_in // groups, K_h, K_w)` and the optional `bias` shape is `(C_out,)`. With `F = (C_in // groups) * K_h * K_w`, both are initialized uniformly over `[-1/sqrt(F), 1/sqrt(F)]`.

With `groups=1`, each output reads every input channel. With `groups=C_in=C_out`, each channel has its own independent filter. A subsequent `1×1` convolution with `groups=1` can mix the channels.

## Example

The first filter takes differences between adjacent columns. The second adds adjacent columns. The width drops from three to two and the channels stay independent.

```python
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
assert nn.Conv2d is nn.Conv
layer = nn.Conv(2, 2, (1, 2), groups=2, bias=False)
layer.weight.assign(jt.array([[[[-1., 1.]]], [[[1., 1.]]]]))
x = jt.array([[[[1., 4., 9.]], [[2., 5., 8.]]]])
y = layer(x).sync()
assert y.location() == "cpu"
assert list(y.shape) == [1, 2, 1, 2]
assert y.tolist() == [[[[3., 5.]], [[7., 13.]]]]
print(y.tolist())
```

Expected output

```text
[[[[3.0, 5.0]], [[7.0, 13.0]]]]
```

## See also

Use `nn.conv2d` in the [functional interface](../functional.en.md) for existing weights and bias. Before passing features to a [linear layer](linear.en.md), decide which spatial positions to keep and pool or flatten accordingly.
