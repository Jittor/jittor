# jittor.transform.ToTensor

`class jittor.transform.ToTensor()`

<!-- implementation -->

把 PIL 图像转成通道在前的 NumPy 数组。对常用的 8 位 RGB 和灰度图像，像素值从 `[0, 255]` 缩放到 `[0, 1]`。要将结果送入模型，可以再用 `jt.array(out)` 创建张量。

## 参数

构造函数无需参数。调用 `transform.ToTensor()(pic)` 时传入图像。

## 调用与返回

| 输入 `pic` | 返回值 | 轴顺序与精度 |
|---|---|---|
| PIL RGB 或 L 图像 | `np.ndarray` | 宽 W 高 H 的 RGB 图像得到 `(3, H, W)`，通道按红、绿、蓝排列。L 图像得到 `(1, H, W)`。两者均为 FP32。 |
| PIL I、I;16 或 F 图像 | `np.ndarray` | 形状为 `(1, H, W)`，分别读取为 `int32`、有符号 `int16` 和 `float32`，均不除以 255。 |
| 二维或三维 NumPy 数组 | `np.ndarray` | 二维输入在最前面加一维，三维输入保留原来的轴顺序。仅 `uint8` 转为 FP32 并乘以 `1/255`，其他类型保留原值和精度。 |
| `jt.Var` | 原对象 | 保留形状、类型和数值。 |

传入等大、同模式的 RGB 图像元组时，每项单独转换，再合并为 `(N, 3, H, W)` 数组。

## 示例

同一组像素分别作为 PIL 图像和 HWC 数组传入。数组路径需要显式交换轴，才能得到 [ImageNormalize](transform-image-normalize.md) 所需的 CHW 布局。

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
