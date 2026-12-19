# jittor.dataset.ImageFolder

`class jittor.dataset.ImageFolder(root, transform=None)`

<!-- implementation -->

Read classification samples from one directory per class. Put images directly inside class directories, for example `train/cat/a.png` and `train/dog/b.png`, and pass `train` as `root`. Construction indexes files. Accessing a sample opens the image with Pillow and converts it to RGB.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `root` | str or os.PathLike | Required | Dataset root. Each immediate subdirectory represents a class. Images directly under the root are skipped. |
| `transform` | callable or None | `None` | Calls `transform(image)` on each RGB PIL image and uses the result as the first sample field. The label stays unchanged. |

## Return value and class indices

Returns a [Dataset](dataset.en.md) subclass instance. `ds[i]` returns an `(image, label)` tuple containing a PIL image by default and a zero-based Python integer label. Inspect the following attributes to check the index.

- `ds.classes` sorts class names by directory name. `ds.class_to_idx` maps each name to its index. Empty directories also receive indices. Training and validation sets build separate mappings, so check that they agree.
- `ds.imgs` stores `(path, index)` pairs and `ds.total_len` counts the images. The case-insensitive extension filter accepts `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif` and `.tiff`. A corrupt file may fail only when read.

## Image shapes and directory layout

Without a transform, default collation stacks equal-sized RGB images into `(B, H, W, 3)` with pixel values still in the range 0 to 255. Labels have shape `(B,)`. For a model expecting `(B, 3, H, W)`, use `transform` to standardize image sizes, reorder axes and rescale pixels as needed.

The current implementation scans nested directories but joins only the class directory and filename. It records `cat/day/a.png` as `cat/a.png`, which can cause a missing file error or load a different image with the same name. Keep files directly under each class directory.

## Example

Create two temporary grayscale images. Check RGB conversion and label order, then produce floating-point arrays with channels first and pixel values in the range 0 to 1.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import jittor as jt
import numpy as np
from PIL import Image
from jittor.dataset import ImageFolder

jt.flags.use_cuda = 0

def channels_first(image):
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    return pixels.transpose(2, 0, 1).copy()

with TemporaryDirectory() as root:
    for name, level in [("dog", 255), ("cat", 0)]:
        folder = Path(root) / name
        folder.mkdir()
        Image.new("L", (4, 2), level).save(folder / "sample.png")

    ds = ImageFolder(root)
    assert ds.class_to_idx == {"cat": 0, "dog": 1}
    image, label = ds[1]
    assert image.mode == "RGB" and label == 1
    assert image.getpixel((0, 0)) == (255, 255, 255)
    ds.set_attrs(transform=channels_first, batch_size=2)
    images, labels = next(iter(ds))
    assert images.sync().location() == "cpu"
    assert list(images.shape) == [2, 3, 2, 4]
    assert labels.tolist() == [0, 1]
    np.testing.assert_array_equal(images.numpy()[:, 0, 0, 0], [0.0, 1.0])
```
