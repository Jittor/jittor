# jittor.transform.ImageNormalize

`class jittor.transform.ImageNormalize(mean, std)`

<!-- implementation -->

Compute `(x - mean) / std` per channel with supplied statistics. For a pretrained model, match the channel order, pixel range and statistics used during training. This transform does not estimate statistics from the current image.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `mean` | sequence of floats | required | One mean per channel, in red, green, blue order for RGB images. A single value applies to all channels. |
| `std` | sequence of floats | required | Positive standard deviations in the same order as the means. A single value broadcasts across channels. |

The constructor converts each sequence to FP32 and reshapes it to `(length, 1, 1)`. The class leaves zero divisors unchecked, so a zero standard deviation can produce infinity or NaN.

## Inputs and output

- For a PIL RGB image of width W and height H, `op(img)` returns an FP32 NumPy array of shape `(3, H, W)`. The calculation is equivalent to dividing pixel values by 255 before applying the supplied statistics. For a two-dimensional PIL grayscale image, use [ToTensor](transform-to-tensor.en.md) first to add the channel axis.
- For an FP32 NumPy array of shape `(C, H, W)` or `(N, C, H, W)`, the output keeps its shape and precision. The formula uses the array values directly. If your statistics assume `[0, 1]`, scale eight-bit arrays accordingly and place the channel axis before the spatial axes.

## Example

Compare passing a PIL image directly with converting it to a CHW array first. The magenta pixel gives channel values of 1, −1 and 2.

```python
import jittor as jt
import numpy as np
from PIL import Image
from jittor import transform

jt.flags.use_cuda = 0
img = Image.new("RGB", (2, 1), (255, 0, 255))
normalize = transform.ImageNormalize(
    mean=[0.5, 0.25, 0.5], std=[0.5, 0.25, 0.25]
)
out = normalize(img)
via_array = normalize(transform.ToTensor()(img))
assert out.shape == (3, 1, 2) and out.dtype == np.float32
np.testing.assert_allclose(out[:, 0, 0], [1, -1, 2], atol=1e-6)
np.testing.assert_allclose(out, via_array, atol=1e-6)
print(out[:, 0, 0].round(4).tolist())
```
