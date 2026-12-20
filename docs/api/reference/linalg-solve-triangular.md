# jittor.linalg.solve_triangular

`jittor.linalg.solve_triangular(a, b, *, upper, left=True, unitriangular=False)`

<!-- implementation -->

用系数矩阵指定的三角部分解线性方程组。适用于已有 [Cholesky](linalg-cholesky.md) 或 [QR](linalg-qr.md) 分解结果的场景。`upper` 必须提供，从它开始的三个选项都只能按名称传入。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `a` | jt.Var | 必填 | 形状 `(..., N, N)` 的系数矩阵，最后两轴必须是方阵。 |
| `b` | jt.Var | 必填 | 右端矩阵。左侧求解形状为 `(..., N, K)`，右侧求解为 `(..., K, N)`。至少需要两维。 |
| `upper` | bool | 必填 | `True` 使用上三角，`False` 使用下三角。另半边被忽略。 |
| `left` | bool | `True` | `True` 解 `A @ X = B`，`False` 解 `X @ A = B`。 |
| `unitriangular` | bool | `False` | `True` 将所用三角矩阵的对角线视为全 1，忽略实际存储的对角元素。 |

## 返回值和形状

返回解 `X`。保留 `b` 的最后两轴，前面的批次轴取两个输入广播后的形状。实现根据加法的类型规则推导公共类型，支持 `float32`、`float64`、`complex64` 和 `complex128`。

单个右端向量需要显式保留一维。左侧求解用 `b.reshape((N, 1))`，右侧求解用 `b.reshape((1, N))`。一维 `b` 会引发 `RuntimeError`。一般方阵可直接使用 [solve](linalg-solve.md)。

## 数值和梯度

除单位对角线模式外，对角线必须非零。接近零的对角元素可能放大舍入误差，也会使梯度变大。验证残差时应使用实际参与求解的三角矩阵。未选中的半边和被忽略的对角线不会贡献系数梯度。`left=False` 对应普通右乘，复数矩阵也不会自动做共轭转置。

## 示例

两次求解都只用上三角。第一次的系数矩阵为 `[[2, 1], [0, 3]]`。第二次改为右侧求解，并将两个对角元素都当作 1。

```python
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
a = jt.array([[2., 1.], [99., 3.]])
b = jt.array([[5.], [3.]])
x = jt.linalg.solve_triangular(a, b, upper=True).sync()
assert x.location() == "cpu"
np.testing.assert_allclose(x.numpy(), [[2.], [1.]], atol=1e-6)

row = jt.array([[2., 5.]])
y = jt.linalg.solve_triangular(a, row, upper=True, left=False, unitriangular=True)
assert list(y.shape) == [1, 2]
np.testing.assert_allclose(y.numpy(), [[2., 3.]], atol=1e-6)
unit = jt.array([[1., 1.], [0., 1.]])
np.testing.assert_allclose((y @ unit).numpy(), row.numpy(), atol=1e-6)
```
