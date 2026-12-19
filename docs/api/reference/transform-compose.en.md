# jittor.transform.Compose

`class jittor.transform.Compose(transforms)`

<!-- implementation -->

Apply a sequence of operations to a sample. A typical pipeline crops or resizes a PIL image, converts it to a channels-first array, then normalizes each channel. Every step receives the result of the preceding one.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `transforms` | sequence of callables | required | Transform instances or functions in execution order. Use `ToTensor()` to create a conversion step. |

## Inputs and output

`pipeline(img)` returns the result of the last step. Composition itself leaves the type, shape and precision to the individual steps. An empty list returns a single input unchanged. If an intermediate result is a tuple, the next step receives that tuple as one argument.

Calling `pipeline(img, label)` from the start unpacks positional arguments at every step. Each intermediate step must return values that can be unpacked for the next call, such as `(new_img, label)`. Wrap image-only operations in a function that also accepts and returns the label.

## Example

Keep the middle two columns of an RGB image four pixels wide and two pixels high. The crop is still a PIL image. Conversion produces an FP32 array of shape `(3, 2, 2)`. The final step maps red channel values of 0 and 1 to −1 and 1.

```python
import jittor as jt
import numpy as np
from PIL import Image
from jittor import transform

jt.flags.use_cuda = 0
pixels = np.zeros((2, 4, 3), dtype=np.uint8)
pixels[:, 2, 0] = 255
pipeline = transform.Compose([
    transform.CenterCrop((2, 2)),
    transform.ToTensor(),
    transform.ImageNormalize([0.5] * 3, [0.5] * 3),
])
out = pipeline(Image.fromarray(pixels))
assert out.shape == (3, 2, 2) and out.dtype == np.float32
np.testing.assert_allclose(out[0], [[-1, 1], [-1, 1]])
np.testing.assert_allclose(out[1:], -1)
print(out[0].tolist())
```

The channel order depends on the input and the order of operations. Passing a three-dimensional NumPy array directly to [ToTensor](transform-to-tensor.en.md) preserves its original axis order.
