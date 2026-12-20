# jittor.transform.ToTensor

`class jittor.transform.ToTensor()`

<!-- implementation -->

Convert a PIL image to a channels-first NumPy array. For common eight-bit RGB and grayscale images, pixel values scale from `[0, 255]` to `[0, 1]`. To feed the result to a model, create a tensor with `jt.array(out)`.

## Parameters

The constructor takes no arguments. Supply the image when calling `transform.ToTensor()(pic)`.

## Inputs and output

| Input `pic` | Return value | Layout and precision |
|---|---|---|
| PIL RGB or L image | `np.ndarray` | An RGB image of width W and height H gives `(3, H, W)` in red, green, blue order. An L image gives `(1, H, W)`. Both use FP32. |
| PIL image in mode I, I;16 or F | `np.ndarray` | Shape `(1, H, W)`, read as `int32`, signed `int16` and `float32`, respectively. Values are kept on their original scale. |
| Two- or three-dimensional NumPy array | `np.ndarray` | A 2D array gains a leading dimension. A 3D array keeps its axis order. Only `uint8` converts to FP32 and scales by `1/255`. Other types retain their values and precision. |
| `jt.Var` | Original object | Shape, dtype and values stay unchanged. |

A tuple of equally sized PIL RGB images is converted item by item and combined into an array of shape `(N, 3, H, W)`.

## Example

Pass the same pixels as a PIL image and as an HWC array. The array path needs an explicit transpose to produce the CHW layout expected by [ImageNormalize](transform-image-normalize.en.md).

```python
import jittor as jt
import numpy as np
from PIL import Image
from jittor import transform

jt.flags.use_cuda = 0
pixels = np.array([[[255, 0, 0], [0, 128, 255]]], dtype=np.uint8)
convert = transform.ToTensor()
chw = convert(Image.fromarray(pixels))
hwc = convert(pixels)
assert chw.shape == (3, 1, 2) and hwc.shape == (1, 2, 3)
assert chw.dtype == hwc.dtype == np.float32
np.testing.assert_allclose(chw[:, 0, 1], [0, 128 / 255, 1])
np.testing.assert_array_equal(chw, hwc.transpose(2, 0, 1))
print(chw.shape, hwc.shape)
```
