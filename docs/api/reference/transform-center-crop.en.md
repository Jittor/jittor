# jittor.transform.CenterCrop

`class jittor.transform.CenterCrop(size)`

<!-- implementation -->

Extract a fixed-size region around the center of an image, keeping the selected pixel values. For classifier evaluation, you can use [Resize](transform-resize.en.md) first and then take a center crop of the required input size.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `size` | int or sequence of ints | required | Height and width of the crop in pixels. A positive integer `n` or a one-element sequence `[n]` gives a square of side `n`. |

## Inputs and output

`op(img)` returns a PIL image. For an input of size `(W, H)` and a requested `size=(h, w)`, the output has PIL size `(w, h)`. RGB images retain RGB order and eight bits per channel. Arrays and `jt.Var` inputs first go through PIL conversion, which quantizes floating-point RGB values to eight bits.

When the crop fits, it starts at `left = round((W - w) / 2)` and `top = round((H - h) / 2)`. Half-integers round to the nearest even integer. For example, width differences of 3 and 5 both give a starting column of 2 (zero-based). If the crop exceeds the image along either axis, ordinary grayscale and RGB images receive zero padding on both sides of that axis. For an odd number of padding pixels, the extra pixel goes on the right or bottom.

## Example

Crop a two-pixel strip from the middle row of a grayscale image of width 5 and height 3. The widths differ by 3, so the crop starts at `round(1.5) = 2` and selects 7 and 8. Keeping only the first four columns before cropping changes the difference to 2. The crop then starts at column 1 and selects 6 and 7.

```python
import jittor as jt
import numpy as np
from PIL import Image
from jittor import transform

jt.flags.use_cuda = 0
img = Image.fromarray(np.arange(15, dtype=np.uint8).reshape(3, 5))
out = transform.CenterCrop((1, 2))(img)
assert out.size == (2, 1)
np.testing.assert_array_equal(np.asarray(out), [[7, 8]])
np.testing.assert_array_equal(np.asarray(out), np.asarray(img)[1:2, 2:4])
print(np.asarray(out).tolist())

out = transform.CenterCrop((1, 2))(img.crop((0, 0, 4, 3)))
assert out.size == (2, 1)
np.testing.assert_array_equal(np.asarray(out), [[6, 7]])
print(np.asarray(out).tolist())
```
