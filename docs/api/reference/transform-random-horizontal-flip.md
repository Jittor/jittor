# jittor.transform.RandomHorizontalFlip

`class jittor.transform.RandomHorizontalFlip(p=0.5)`

<!-- implementation -->

按给定概率左右翻转一张图像，适合镜像后类别仍不变的训练样本。如果任务需要辨别文字或左右方向，翻转可能改变标签含义。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `p` | float | `0.5` | 翻转概率，取值范围为 `[0, 1]`。`0` 保留方向，`1` 每次都翻转。 |

## 调用与返回

`op(img)` 每次调用都用 Python 的 `random.random() < p` 决定是否翻转。返回 PIL 图像，宽度 W 和高度 H 不变。翻转时，横坐标从 `x` 变为 `W - 1 - x`，行号不变。RGB 图像保持通道顺序和每通道 8 位的精度。

即使 `p=0`，输入数组或 `jt.Var` 也会先转换为 PIL 图像。浮点 RGB 值会乘以 255 再转为 `uint8`，建议将翻转放在 [ImageNormalize](transform-image-normalize.md) 之前。

图像和分割掩码需要同步翻转。若分别调用两次随机变换，可能只翻转其中一张。可以先抽样一次，再对两张 PIL 图像同时调用 `transform.hflip` 或同时保持原样。

## 示例

用两个端点概率稳定检查两条路径。翻转后每行的像素次序逆转，每个像素内部的 RGB 分量顺序保持不变。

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
