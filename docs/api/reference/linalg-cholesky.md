# jittor.linalg.cholesky

`jittor.linalg.cholesky(x)`

<!-- implementation -->

把实对称正定矩阵分解为 `x = L @ L.T`。下三角因子 `L` 的对角线为正。对于复厄米正定矩阵，关系为 `x = L @ L.H`，这里 `H` 表示共轭转置。得到因子后，可用两次三角求解处理具有相同系数矩阵的多个方程组。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 形状 `(..., M, M)` 的正定矩阵。建议实数输入使用 `float32` 或 `float64`，前面的轴为批次轴。 |

## 返回值与用法

返回与输入同形状的下三角张量 `L`。每个批次独立分解。此接口只接收 `x`，如需上三角因子，可对实数结果用 `L.transpose(-2, -1)`，复数结果还需调用 `.conj()`。批量矩阵只交换最后两轴。

用实数因子求解 `x @ z = b` 时，先解 `L @ y = b`，再解 `L.T @ z = y`。两步分别给 [solve_triangular](linalg-solve-triangular.md) 传 `upper=False` 和 `upper=True`。把多个右端项按列放在 `b` 里即可复用同一分解。

## 正定性与梯度

- 请先确认输入对称或厄米。分解可能只读取一个三角部分，成功返回并不能验证另一半的数值。
- 半正定矩阵可能有零特征值，无法保证分解成功。非正定输入的错误可能在同步时才出现。若用 `B @ B.T` 构造实对称矩阵，`B` 需行满秩。加正对角项会改变原问题，只有模型允许正则化时才这样做。
- 反向传播通过三角方程计算并对输入梯度做对称化，复数时做厄米化。接近正定边界时，小对角元素可能导致很大的梯度。

## 示例

矩阵的下三角因子为 `[[2, 0], [1, 3]]`。先重构原矩阵，再用该因子解出列向量 `[1, 2]`。

```python
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
a = jt.array([[4., 2.], [2., 10.]])
lower = jt.linalg.cholesky(a).sync()
assert lower.location() == "cpu"
np.testing.assert_allclose(lower.numpy(), [[2., 0.], [1., 3.]], atol=1e-6)
upper = lower.transpose(-2, -1)
np.testing.assert_allclose((lower @ upper).numpy(), a.numpy(), atol=1e-6)

b = jt.array([[8.], [22.]])
y = jt.linalg.solve_triangular(lower, b, upper=False)
z = jt.linalg.solve_triangular(upper, y, upper=True)
np.testing.assert_allclose(z.numpy(), [[1.], [2.]], atol=1e-6)
```
