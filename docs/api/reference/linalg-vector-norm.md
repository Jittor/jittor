# jittor.linalg.vector_norm

`jittor.linalg.vector_norm(x, ord=2, dim=None, keepdim=False)`

<!-- implementation -->

把指定轴上的元素视为一个向量，计算长度、绝对值之和或其他阶的范数。对形状为 `(N, D)` 的特征，`dim=-1` 分别计算各行的长度。省略 `dim` 则把整个张量展平成一个向量，只计算一个值。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 输入张量，计算长度时建议使用浮点类型。 |
| `ord` | int 或 float | `2` | 阶数。默认计算欧氏长度，也可以指定 `0`、`1`、其他有限阶数、`float('inf')` 或 `float('-inf')`。 |
| `dim` | int、整数元组或 None | `None` | 指定一个轴或一组共同归约的轴。负轴从末尾计数。默认归约所有元素。 |
| `keepdim` | bool | `False` | `True` 将归约轴保留为长度 1，便于将结果广播回输入。 |

## 返回值与阶数

返回 `jt.Var`。默认去掉归约轴。若 `x` 形状为 `(B, C, H, W)`，设置 `dim=(2, 3)` 得到 `(B, C)`，再设 `keepdim=True` 得到 `(B, C, 1, 1)`。设置 `dim=None, keepdim=True` 时，非标量输入的每一轴都保留为长度 1。

| `ord` | 每个向量的结果 |
|---|---|
| `2` | 平方和的平方根 |
| `1` | 绝对值之和 |
| `0` | 非零元素个数 |
| `float('inf')` 或 `float('-inf')` | 最大或最小绝对值 |
| 其他有限非零值 `p` | `sum(abs(x) ** p) ** (1 / p)` |

对于二维矩阵，默认值是所有元素的欧氏长度，也就是 Frobenius 范数。若想计算最大奇异值，可用 `jt.linalg.matrix_norm(x, ord=2)`。

## 数值和梯度

非零实向量的二范数梯度为 `x / norm`。全零向量处没有唯一导数。零阶计数不适合作为需要梯度的训练目标，最大值或最小值并列时梯度也可能不唯一。较大正阶数容易使幂运算溢出，负阶数遇到零元素时会涉及零的负次幂。

归一化时，先用 `keepdim=True` 保留轴，再给分母设置正下限，避免零行除以零。若还需对零行稳定求导，可改用 `sqrt(sum(x * x) + eps)` 作为平滑分母，注意它会改变非常短的向量的缩放比例。

## 示例

两行的长度是 5 和 12，整个张量的长度为 13。保留最后一轴后可直接逐行归一化。

```python
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[3., -4.], [0., 12.]])
lengths = jt.linalg.vector_norm(x, dim=-1, keepdim=True).sync()
assert lengths.location() == "cpu"
assert list(lengths.shape) == [2, 1]
np.testing.assert_allclose(lengths.numpy(), [[5.], [12.]], atol=1e-6)
assert abs(jt.linalg.vector_norm(x).item() - 13.) < 1e-6
counts = jt.linalg.vector_norm(x, ord=0, dim=1)
assert counts.tolist() == [2., 1.]
unit = x / jt.maximum(lengths, 1e-8)
np.testing.assert_allclose(unit.numpy(), [[0.6, -0.8], [0., 1.]], atol=1e-6)
```
