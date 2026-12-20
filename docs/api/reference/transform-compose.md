# jittor.transform.Compose

`class jittor.transform.Compose(transforms)`

<!-- implementation -->

按给定顺序处理样本。常见做法是先在 PIL 图像上裁剪或缩放，再转成通道在前的数组，最后按通道归一化。每一步都接收上一步的结果。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `transforms` | 可调用对象序列 | 必填 | 按执行顺序列出已构造的变换或函数。要执行转换，请写 `ToTensor()`。 |

## 调用与返回

`pipeline(img)` 返回最后一步的结果。组合本身不改变类型、形状或精度。空列表会让单个输入原样返回。若某一步输出元组，下一步仍将整个元组作为一个参数接收。

如果一开始就调用 `pipeline(img, label)`，则每一步都会展开位置参数。中间步骤需要返回能展开成下一步参数的结果，例如 `(new_img, label)`。只接收图像的变换需要先用函数包装。

## 示例

从宽 4 高 2 的 RGB 图像中取中间两列。裁剪后仍是 PIL 图像，随后得到形状为 `(3, 2, 2)` 的 FP32 数组。最后一步将红色通道的 0 和 1 映射到 −1 和 1。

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

这里的通道顺序取决于输入和变换顺序。若直接把三维 NumPy 数组交给 [ToTensor](transform-to-tensor.md)，它会保留原来的轴顺序。
