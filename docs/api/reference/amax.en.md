# jittor.amax

`jittor.amax(input, dim=None, keepdim=False, keepdims=None)`

<!-- implementation -->

Find maxima across a group of axes. For multichannel image features, reduce height and width together to find each feature map's peak. Retain those axes for channel-wise scaling.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | jt.Var | Required | Real input tensor. For the largest magnitude, apply `jt.abs(input)` first. |
| `dim` | int, tuple, list or None | `None` | Default to the maximum over all elements. Supply multiple axes in one sequence, for example `(-2, -1)`. |
| `keepdim` | bool | `False` | Set to `True` to keep each reduced axis at length 1. |
| `keepdims` | bool or None | `None` | Overrides `keepdim` when set to a non-`None` value. |

## Return value, indices and gradients

Returns a `jt.Var` containing only maxima. For input `(N, C, H, W)`, `dim=(-2, -1)` gives `(N, C)` or `(N, C, 1, 1)` with retained axes. Omitting axes while keeping dimensions gives `(1, 1, 1, 1)`. Reducing a length-zero axis raises an error.

Native [max](max.en.md) and `amax` use the same maximum calculation. In a joint reduction, all tied maxima in a group share the gradient equally. Reducing axes in separate steps can group ties differently and change their gradient shares. If you need positions, merge spatial axes and use `jt.argmax(x.flatten(2), -1)` for flat indices and peaks. See [argmax](argmax.en.md).

## Example

Each of two feature maps has four elements. Scale each map by its largest absolute value. A positive floor on the denominator avoids division by zero for an all-zero feature map.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[[[-4., 2.], [1., 0.]], [[0., 0.], [0., 0.]]]])
scale = jt.amax(jt.abs(x), dim=(-2, -1), keepdims=True).sync()
assert scale.location() == "cpu" and list(scale.shape) == [1, 2, 1, 1]
assert scale.tolist() == [[[[4.]], [[0.]]]]
scaled = x / jt.maximum(scale, 1e-6)
assert scaled.tolist() == [[[[-1., 0.5], [0.25, 0.]], [[0., 0.], [0., 0.]]]]
assert jt.amax(x, dim=(2, 3)).tolist() == [[2., 0.]]
```
