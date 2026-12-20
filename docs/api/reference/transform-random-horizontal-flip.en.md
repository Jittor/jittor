# jittor.transform.RandomHorizontalFlip

`class jittor.transform.RandomHorizontalFlip(p=0.5)`

<!-- implementation -->

Mirror an image from left to right with a given probability. This augmentation suits training samples whose class survives mirroring. Tasks involving text or left and right directions may need a different label after a flip.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `p` | float | `0.5` | Flip probability in `[0, 1]`. Set it to `0` to keep the orientation or `1` to flip every time. |

## Inputs and output

Each call to `op(img)` uses Python's `random.random() < p` to decide whether to flip. The result is a PIL image with the same width W and height H. A flip moves column `x` to `W - 1 - x` and leaves row indices unchanged. RGB images keep their channel order and eight bits per channel.

Even at `p=0`, an array or `jt.Var` first goes through PIL conversion. Floating-point RGB values are multiplied by 255 and converted to `uint8`. Apply the flip before [ImageNormalize](transform-image-normalize.en.md).

An image and its segmentation mask need the same flip decision. Calling the random transform twice can flip just one of them. Sample once and either call `transform.hflip` on both PIL images or keep both unchanged.

## Example

Use the two endpoint probabilities to check both outcomes deterministically. The flip reverses the order of pixels in each row and preserves the order of RGB components within each pixel.

```python
import jittor as jt
import numpy as np
from PIL import Image
from jittor import transform

jt.flags.use_cuda = 0
pixels = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
img = Image.fromarray(pixels)
same = transform.RandomHorizontalFlip(p=0)(img)
flipped = transform.RandomHorizontalFlip(p=1)(img)
assert flipped.size == (3, 2) and flipped.mode == "RGB"
np.testing.assert_array_equal(np.asarray(same), pixels)
np.testing.assert_array_equal(np.asarray(flipped), pixels[:, ::-1, :])
assert flipped.getpixel((0, 0)) == (6, 7, 8)
print(flipped.getpixel((0, 0)))
```
