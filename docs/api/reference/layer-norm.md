# jittor.nn.LayerNorm

`class jittor.nn.LayerNorm(normalized_shape, eps: float = 1e-05, elementwise_affine: bool = True, bias: bool = True, device=None, dtype=None) -> None`

<!-- implementation -->

沿输入的一个或多个末尾维度归一化。例如文本特征形状为 `(批量, 词数, 特征数)` 时，`nn.LayerNorm(特征数)` 分别计算每个词的均值和方差。改变同一句话中的其他词不会影响当前词的归一化结果。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `normalized_shape` | int 或整数序列 | 必填 | 要一起归一化的末尾维度大小。整数 `D` 等价于 `(D,)`。 |
| `eps` | float | `1e-05` | 开平方前加到方差上的小正数，防止除以零。 |
| `elementwise_affine` | bool | `True` | 为归一化区域的每个位置学习缩放系数，可同时学习偏置。关闭时 `weight` 和 `bias` 均为 `None`。 |
| `bias` | bool | `True` | 启用仿射变换时是否学习偏置。设为 `False` 可只学习缩放。 |
| `device` | 设备描述或 None | `None` | 原生构造函数忽略此参数。可用 `layer.to(device=...)` 移动参数。 |
| `dtype` | 数据类型或 None | `None` | 原生构造函数忽略此参数，按 FP32 初始化可学习参数。可用 `layer.to(dtype=...)` 转换。 |

签名中的 `-> None` 是初始化方法的返回注解。调用 `nn.LayerNorm(...)` 得到一个可重复使用的层。

## 调用与返回

`layer(x) → jt.Var`。输入 `x` 为浮点张量，输出形状与输入相同。设输入形状为 `(N, L, D)`，下面两种设置的计算范围不同。

| 构造方式 | 每组统计量覆盖的值 | 默认参数形状 |
|---|---|---|
| `nn.LayerNorm(D)` | 一个词的 `D` 个特征，每个词独立 | `(D,)` |
| `nn.LayerNorm((L, D))` | 一条样本的全部 `L × D` 个值，每条样本独立 | `(L, D)` |

每组先计算均值 `mean` 和平均平方偏差 `var`，再计算 `z = (x - mean) / sqrt(var + eps)`。启用仿射变换后，输出为 `z * weight + bias`，省略偏置时只乘权重。不同组共享同一组参数。`reset_parameters()` 将已有权重恢复为 1，已有偏置恢复为 0。

训练和评估都从当前输入计算统计量，不保存累计均值或方差。若需要按通道汇总同一批中所有样本的统计量，参阅 [BatchNorm](batch-norm.md)。

## 示例

前两个词的特征相差一个固定偏移，减去各自均值后结果一致。第三个词的两个特征相同，归一化后都为 0。

```python
import numpy as np
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
layer = nn.LayerNorm(2, bias=False)
x = jt.array([[[1.0, 3.0], [11.0, 13.0], [5.0, 5.0]]])
y = layer(x).sync()
assert y.location() == "cpu"
assert list(y.shape) == [1, 3, 2]
assert list(layer.weight.shape) == [2] and layer.bias is None
expected = [[[-1.0, 1.0], [-1.0, 1.0], [0.0, 0.0]]]
np.testing.assert_allclose(y.numpy(), expected, atol=1e-5)
layer.eval()
np.testing.assert_allclose(layer(x).numpy(), expected, atol=1e-5)
print(y.numpy().round(3).tolist())
```

输出保留三位小数。

```text
[[[-1.0, 1.0], [-1.0, 1.0], [0.0, 0.0]]]
```

## 形状不匹配

`normalized_shape` 必须非空，维数不能超过输入维数，并且要逐维匹配输入末尾，否则前向计算会抛出 `ValueError`。例如输入 `(2, 3, 4)` 时，`(3, 4)` 可用，`12` 要求最后一维恰好为 12。若要允许不同的序列长度，通常只传特征数 `4`。
