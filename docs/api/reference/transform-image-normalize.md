# jittor.transform.ImageNormalize

`class jittor.transform.ImageNormalize(mean, std)`

<!-- implementation -->

用给定的均值和标准差逐通道计算 `(x - mean) / std`。例如使用预训练模型时，应沿用训练阶段的通道顺序、像素范围和统计量。这个变换不会从当前图像估计均值或标准差。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `mean` | 浮点数序列 | 必填 | 每个通道的均值。RGB 图像按红、绿、蓝排列。只给一个值可供所有通道共用。 |
| `std` | 浮点数序列 | 必填 | 每个通道的标准差，顺序与均值一致。各项应大于零。只给一个值时沿通道广播。 |

构造时两个序列都转为 FP32，并整理为 `(长度, 1, 1)`。本类未检查除数是否为零，使用零标准差可能产生无穷大或 NaN。

## 调用与返回

- 传入宽 W 高 H 的 PIL RGB 图像时，`op(img)` 返回形状为 `(3, H, W)` 的 FP32 NumPy 数组。计算等价于先将像素除以 255，再使用给定的均值和标准差。二维 PIL 灰度图应先经过 [ToTensor](transform-to-tensor.md) 加上通道轴。
- 传入形状为 `(C, H, W)` 或 `(N, C, H, W)` 的 FP32 NumPy 数组时，输出保持形状和精度。公式直接使用数组中的值。若统计量基于 `[0, 1]`，先将 8 位数组按相同尺度转换，并确保通道轴排在空间轴之前。

## 示例

比较直接传入 PIL 图像和先转成 CHW 数组两条路径。输入像素为品红色，三个通道分别得到 1、−1 和 2。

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
