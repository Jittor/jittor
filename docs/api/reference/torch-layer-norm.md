# torch.nn.LayerNorm

`class torch.nn.LayerNorm(*args, **kwargs)`

<!-- implementation -->

按输入末尾的一组轴归一化。常见调用 `torch.nn.LayerNorm(H)` 对形状为 `(B, T, H)` 的序列逐位置统计 H 个特征。同批其他样本和其他时间步不会改变这个位置的结果。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 见下文 | 依次为 `normalized_shape`、`eps`、`elementwise_affine`、`bias`、`device`、`dtype`。必须指定归一化形状。 |
| `**kwargs` | 关键字参数 | 无 | 可按上述名称指定尚未按位置提供的参数，例如 `normalized_shape=4, bias=False`。 |

兼容层展示的是包装函数的签名，实际转发给原生 [LayerNorm](layer-norm.md) 的构造函数。

- `normalized_shape` 可为整数或非空的整数序列。传 `H` 时只归一化末轴，传 `(T, H)` 时对每个样本的全部位置和特征一起归一化。指定尺寸须与输入末尾各轴逐一匹配。
- `eps=1e-5` 加到方差上再开平方。`elementwise_affine=True` 为归一化区域的每个位置学习一个缩放和一个偏置。`bias=False` 只取消偏置。关闭仿射变换时两个参数均为 `None`。
- `device=None` 和 `dtype=None` 默认沿用当前设备和 Torch 默认浮点类型。兼容层会将构造参数应用于新建的权重。

## 调用与返回

`layer(x)` 返回同形状张量。每组先减去本组均值，再除以 `sqrt(var + eps)`，方差分母为组内元素数。可选的 `weight` 和 `bias` 形状均为 `normalized_shape`。训练和评估都使用当前输入，无需累计统计量。

## 示例

两行特征的均值不同，按各自的均值和方差归一化后得到近似相等的结果。

```python
from jittor.compat.shim import activate
activate()
import torch

import numpy as np

layer = torch.nn.LayerNorm(2, bias=False, device="cpu")
x = torch.tensor([[[1., 3.], [10., 14.]]], device="cpu")
y = layer(x)
assert y.sync().location() == "cpu" and tuple(y.shape) == (1, 2, 2)
assert tuple(layer.weight.shape) == (2,) and layer.bias is None
np.testing.assert_allclose(y.detach().numpy(), [[[-1., 1.], [-1., 1.]]], atol=1e-5)
print(tuple(y.shape))
```
