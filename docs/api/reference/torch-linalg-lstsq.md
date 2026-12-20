# torch.linalg.lstsq

`torch.linalg.lstsq(A, B, rcond=None, *, driver=None)`

<!-- implementation -->

为方程 `A @ X = B` 寻找最小二乘解，使各列残差的平方和最小。适用于方程数多于未知量的拟合问题。可逆方阵的精确求解见 [`solve`](torch-linalg-solve.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `A` | Tensor | 必填 | 形状 `(..., m, n)` 的系数矩阵，类型为 `float32`、`float64`、`complex64` 或 `complex128`。 |
| `B` | Tensor | 必填 | 形状 `(..., m)` 或 `(..., m, k)`，类型和设备必须与 `A` 一致。每列是一个右端向量。建议与 `A` 使用相同批次维度。 |
| `rcond` | float 或 None | `None` | 判定有效秩的相对阈值。默认取 `max(m, n) * eps`，其中 `eps` 是对应实数精度的机器精度。负值改用 `eps`。`'gels'` 忽略此参数。 |
| `driver` | str 或 None | `None` | 仅限关键字。CPU 默认 `'gelsy'`，还接受 `'gels'`、`'gelsd'`、`'gelss'`。CUDA 设备只接受 `'gels'`。不支持的选项引发 `RuntimeError`。 |

## 返回值与形状

返回具名元组 `(solution, residuals, rank, singular_values)`。未提供的诊断信息用形状 `(0,)` 的空张量表示。空残差不能说明拟合误差为零。

| 字段 | 非空时的含义 |
|---|---|
| `solution` | 矩阵右端得到 `(..., n, k)`，向量右端得到 `(..., n)`。若 `B.ndim == A.ndim - 1`，兼容层会将 `B` 当作向量。 |
| `residuals` | 每列的残差绝对值平方和，形状 `(..., k)`。向量右端仍保留末尾长度为 1 的轴。 |
| `rank` | 每个系数矩阵的有效秩，`int64` 张量，形状为 `A.shape[:-2]`。单个矩阵得到标量。 |
| `singular_values` | 按降序排列的奇异值，形状 `(..., min(m, n))`。 |

## 算法与诊断信息

- `'gels'` 假定满秩，使用 QR 分解和三角求解。宽矩阵通过共轭转置的 QR 分解求最小范数解。秩和奇异值字段为空，仅当 `m > n` 时返回残差。
- 其余三个选项在兼容层都使用精简 [`SVD`](torch-linalg-svd.md)，只对严格大于 `rcond * 最大奇异值` 的奇异值取倒数。三者都返回有效秩。`'gelsy'` 的残差和奇异值字段为空。
- `'gelsd'` 和 `'gelss'` 返回奇异值。仅当 `m > n` 且整批矩阵均为列满秩时返回残差。其他情况可以从 `B - A @ X` 自行计算。

## 示例：查看无法拟合的观测

第三行系数全为零，因此预测值总是零。第三条观测是 3，这一行单独产生 9 的残差平方和。

```python
from jittor.compat.shim import activate
activate()
import torch

A = torch.tensor([[1., 0.], [0., 2.], [0., 0.]], device="cpu")
B = torch.tensor([[1.], [4.], [3.]], device="cpu")
fit = torch.linalg.lstsq(A, B, driver="gelsd")
assert fit.solution.sync().location() == "cpu"
assert tuple(fit.solution.shape) == (2, 1)
assert fit.rank.item() == 2 and tuple(fit.residuals.shape) == (1,)
assert abs(fit.residuals.item() - 9.) < 1e-5
assert fit.singular_values.tolist() == [2., 1.]
assert fit.solution.tolist() == [[1.], [2.]]
print(fit.solution.tolist(), fit.residuals.tolist())
```

```text
[[1.0], [2.0]] [9.0]
```
