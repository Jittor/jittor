# jittor.transform.Resize

`class jittor.transform.Resize(size, mode=2)`

<!-- implementation -->

将图像缩放到指定高度和宽度。分类模型若要求固定的正方形输入，可用 `Resize(224)`。原图为长方形时，这会改变宽高比。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `size` | int 或整数序列 | 必填 | 正整数 `n` 或单元素序列 `[n]` 指定 `(n, n)`。两个元素依次指定高度和宽度，单位为像素。 |
| `mode` | int 或 Pillow 重采样枚举 | `2` | 默认使用双线性插值。缩放类别掩码时用 `Image.NEAREST`，以免插值产生新的类别编号。 |

## 调用与返回

`op(img)` 返回 PIL 图像，属性 `size` 的顺序为 `(宽, 高)`。普通 RGB 图像保持 RGB 通道顺序和每通道 8 位的精度。传入数组或 `jt.Var` 时会先转换为 PIL 图像，浮点 RGB 数据会乘以 255 再转为 `uint8`。建议在归一化之前缩放。

如果希望把短边缩放到 `n` 并按比例计算长边，可以对 PIL 图像调用小写函数 `transform.resize(img, n)`。类 `Resize` 会先把单个数展开为两个相同的尺寸。

## 示例

把两列灰度值放大到四列。最近邻插值会将每个像素复制到相邻两列。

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
