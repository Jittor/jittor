# jittor.linalg.solve

`jittor.linalg.solve(a, b)`

<!-- implementation -->

求解线性方程组 `A @ X = B`。当目标是求解而非保存逆矩阵时，可直接传入系数矩阵和右端项。多个右端项可以按列拼在一起。已知系数矩阵为三角矩阵时，也可使用 [solve_triangular](linalg-solve-triangular.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `a` | jt.Var | 必填 | 形状 `(..., M, M)` 的可逆方阵。前面的轴表示批次。 |
| `b` | jt.Var | 必填 | 长度为 `M` 的向量、与 `a.shape[:-1]` 完全同形的向量批次，或形状 `(..., M, K)` 的矩阵。建议两个输入使用相同的浮点类型。 |

## 返回值与形状

返回解张量 `X`。实现先把向量变成单列矩阵，广播两个输入的批次轴，求解后仅对原本判定为向量的右端项去掉最后一轴。

| `a` | `b` | 返回形状 | 含义 |
|---|---|---|---|
| `(3, 2, 2)` | `(2,)` | `(3, 2)` | 三个系统共用一个向量 |
| `(3, 2, 2)` | `(3, 2)` | `(3, 2)` | 每个系统各有一个向量 |
| `(3, 2, 2)` | `(2, 1)` | `(3, 2, 1)` | 共用一列，保留列轴 |
| `(3, 2, 2)` | `(1, 2, 4)` | `(3, 2, 4)` | 共用四个右端项 |

当 `a` 形状为 `(2, 2, 2)` 时，`(2, 2)` 的 `b` 恰好符合向量批次规则。要让两个系统共用同一张两列矩阵，请将 `b` 整理成 `(1, 2, 2)`。

## 数值和梯度

奇异矩阵无法得到唯一解，错误可能到同步时才出现。接近奇异时，输入的微小变化会放大到解和梯度中。用 `A @ X - B` 检查残差，同时注意小残差并不能保证病态系统的解准确。

对实数矩阵和上游梯度 `G`，右端项梯度 `D` 满足 `A.T @ D = G`，系数矩阵梯度为 `-D @ X.T`。向量按单列计算，广播的批次轴会累加梯度。复数情形用共轭转置。

## 示例

方程 `2x + y = 5` 和 `x + 3y = 5` 的解是 `(2, 1)`。检查向量和列矩阵两种形状，并计算解之和对右端项的梯度。

```python
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
a = jt.array([[2., 1.], [1., 3.]])
b = jt.array([5., 5.]).start_grad()
x = jt.linalg.solve(a, b)
db = jt.grad(x.sum(), b)
assert x.sync().location() == "cpu"
assert list(x.shape) == [2]
np.testing.assert_allclose(x.numpy(), [2., 1.], atol=1e-6)
np.testing.assert_allclose(db.numpy(), [0.4, 0.2], atol=1e-6)
column = jt.linalg.solve(a, b.reshape((2, 1)))
assert list(column.shape) == [2, 1]
np.testing.assert_allclose((a @ column).numpy(), [[5.], [5.]], atol=1e-6)
```
