# jittor.dataset.ImageFolder

`class jittor.dataset.ImageFolder(root, transform=None)`

<!-- implementation -->

把按类别分目录的图片读成分类样本。将图片直接放在类别目录下，例如 `train/cat/a.png` 和 `train/dog/b.png`，再把 `train` 传给 `root`。构造时建立文件索引，访问样本时才用 Pillow 打开图片并转为 RGB。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `root` | str 或 os.PathLike | 必填 | 数据集根目录。每个直接子目录代表一类。根目录中的图片不参与取样。 |
| `transform` | callable 或 None | `None` | 对每张 RGB 格式的 PIL 图片调用 `transform(image)`，返回值作为样本的第一个字段。标签保持原值。 |

## 返回值与类别编号

返回 [Dataset](dataset.md) 子类实例。`ds[i]` 返回二元组 `(image, label)`，默认包含一张 PIL 图片和一个从 0 开始的 Python 整数标签。可用以下属性核对数据。

- `ds.classes` 按目录名排序，`ds.class_to_idx` 把名称映射到编号。空目录也占一个编号。训练集和验证集分别建表，请检查两者的映射是否一致。
- `ds.imgs` 保存 `(路径, 编号)` 对，`ds.total_len` 是图片条数。筛选扩展名时忽略大小写，接受 `.jpg`、`.jpeg`、`.png`、`.bmp`、`.tif` 和 `.tiff`。文件损坏时可能在取样阶段才报错。

## 图片形状与目录限制

不设置变换时，默认合批把同尺寸 RGB 图片堆成 `(B, H, W, 3)`，像素仍在 0 到 255 之间，标签形状为 `(B,)`。若模型需要 `(B, 3, H, W)`，请用 `transform` 统一尺寸、调整轴顺序并按需缩放像素值。

当前实现会扫描类别目录的下层目录，却只用类别目录和文件名拼接路径。`cat/day/a.png` 会被记录为 `cat/a.png`，读取时可能找不到文件，或误读同名图片。每个类别下请使用单层文件布局。

## 示例

临时创建两张灰度图。先验证 RGB 转换与标签顺序，再把图像转为通道在前、像素值在 0 到 1 之间的浮点数组。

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
