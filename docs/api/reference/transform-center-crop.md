# jittor.transform.CenterCrop

`class jittor.transform.CenterCrop(size)`

<!-- implementation -->

从图像中心截取固定大小的区域，保留选中像素的原值。验证分类模型时，可以先用 [Resize](transform-resize.md) 调整尺寸，再用中心裁剪得到固定的模型输入。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `size` | int 或整数序列 | 必填 | 裁剪区域的高度和宽度，以像素为单位。正整数 `n` 或单元素序列 `[n]` 指定边长为 `n` 的正方形。 |

## 调用与返回

`op(img)` 返回 PIL 图像。输入尺寸为 `(W, H)`，请求 `size=(h, w)` 时，输出的 `size` 为 `(w, h)`。RGB 图像仍按 RGB 顺序保存，每通道 8 位。数组和 `jt.Var` 输入会先转为 PIL 图像，浮点 RGB 值在此过程中会量化为 8 位。

起点为 `left = int((W - w) / 2)`、`top = int((H - h) / 2)`，小数部分向零截断。若要去掉奇数列，右侧会比左侧多去掉一列。裁剪框超出原图时，Pillow 在普通灰度或 RGB 图像的越界部分填零。

## 示例

从宽 5 高 3 的灰度图中截取宽 2 高 1 的区域。横向差为 3，因此第一列的索引是 1，取到中间一行的 6 和 7。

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
