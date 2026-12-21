# jittor.transform.Resize

`class jittor.transform.Resize(size, mode=2)`

<!-- implementation -->

Resize an image to a specific height and width. Use `Resize(224)` when a classifier expects a square input. This changes the aspect ratio of a rectangular image.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `size` | int or sequence of ints | required | A positive integer `n` or a one-element sequence `[n]` gives `(n, n)`. Two elements specify height and width in pixels, in that order. |
| `mode` | int or Pillow resampling enum | `2` | Defaults to bilinear interpolation. Use `Image.NEAREST` for class masks to avoid interpolating new class IDs. |

## Inputs and output

`op(img)` returns a PIL image whose `size` is `(width, height)`. Standard RGB images retain the RGB channel order and eight bits per channel. Arrays and `jt.Var` inputs first go through PIL conversion, which multiplies floating-point RGB values by 255 and casts them to `uint8`. Resize before normalization.

To set the shorter side to `n` and scale the longer side proportionally, call the lowercase function `transform.resize(img, n)` on a PIL image. The `Resize` class expands a single number to two equal dimensions first.

## Example

Expand two grayscale columns into four. Nearest-neighbor interpolation duplicates each pixel across two adjacent columns.

```python
import jittor as jt
import numpy as np
from PIL import Image
from jittor import transform

jt.flags.use_cuda = 0
img = Image.fromarray(np.array([[10, 90]], dtype=np.uint8))
out = transform.Resize((2, 4), mode=Image.NEAREST)(img)
assert out.size == (4, 2) and out.mode == "L"
np.testing.assert_array_equal(np.asarray(out), [[10, 10, 90, 90]] * 2)
assert transform.Resize(2)(img).size == (2, 2)
assert transform.resize(img, 2).size == (4, 2)
print(np.asarray(out).tolist())
```
