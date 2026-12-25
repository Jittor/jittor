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

The crop starts at `left = int((W - w) / 2)` and `top = int((H - h) / 2)`, truncating toward zero. When removing an odd number of columns, the crop discards one extra column on the right. For ordinary grayscale or RGB images, Pillow fills any part of the crop outside the image with zeros.

## Example

Take a crop two pixels wide and one pixel high from a grayscale image of width 5 and height 3. The widths differ by 3, so the crop starts at column index 1 and takes values 6 and 7 from the middle row.

```python
import jittor as jt
import numpy as np
from PIL import Image
from jittor import transform

jt.flags.use_cuda = 0
img = Image.fromarray(np.arange(15, dtype=np.uint8).reshape(3, 5))
out = transform.CenterCrop((1, 2))(img)
assert out.size == (2, 1)
np.testing.assert_array_equal(np.asarray(out), [[6, 7]])
print(np.asarray(out).tolist())
```
