# torch.linalg.solve

`torch.linalg.solve(A, B, *, left=True, out=None)`

<!-- implementation -->

求解系数矩阵可逆的线性方程组。默认在未知量左侧乘以系数矩阵，求 `A @ X = B` 的解。多个右端向量可以按列拼成一个矩阵，一次求出所有解。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `A` | Tensor | 必填 | 形状 `(..., n, n)` 的浮点或复数方阵，每个矩阵都必须可逆。 |
| `B` | Tensor | 必填 | 常数向量或矩阵。建议与 `A` 的类型和设备一致。矩阵的批次维度应能与 `A` 广播。 |
| `left` | bool | `True` | 仅限关键字。设为 `False` 时求 `X @ A = B`，此时 `B` 应为矩阵。 |
| `out` | Tensor 或 None | `None` | 仅限关键字。若提供，兼容层计算后调用 `out.assign(result)`，返回同一个 `out` 对象。建议预先匹配解的形状、类型和设备。 |

## 返回值与形状

返回解张量 `X`。下表的 `...` 在输出列表示广播后的批次维度。

| 方程 | `B` | `X` |
|---|---|---|
| `A @ X = B`，单个共享向量 | `(n,)` | `(..., n)` |
| `A @ X = B`，每个矩阵一个向量 | 与 `A.shape[:-1]` 完全相同 | `(..., n)` |
| `A @ X = B`，每列一个向量 | `(..., n, k)` | `(..., n, k)` |
| `X @ A = B`，每行一个向量 | `(..., k, n)` | `(..., k, n)` |

原生 [`jittor.linalg.solve`](linalg-solve.md) 将一维输入或形状正好等于 `A.shape[:-1]` 的输入视为向量。共享矩阵与一批向量可能形状相同，遇到歧义时给共享矩阵显式添加大小为 1 的批次轴。右乘形式通过转置两个输入的最后两轴、调用原生求解器、再转置结果实现，单行右端应写成 `(1, n)`。

求解后可把 `X` 代入原方程检查残差。奇异矩阵可能导致求解失败。矩形或秩不足的系统可使用 [`lstsq`](torch-linalg-lstsq.md)。

## 示例：在未知量的两侧分别乘以系数矩阵

同一个非对称矩阵分别作用于列向量和行向量。右端的数值相同，两个解不同。

```python
from jittor.compat.shim import activate
activate()
import torch

A = torch.tensor([[2., 1.], [0., 2.]], device="cpu")
b = torch.tensor([6., 4.], device="cpu")
column = torch.linalg.solve(A, b)
row = torch.linalg.solve(A, b.reshape(1, 2), left=False)
assert column.sync().location() == row.sync().location() == "cpu"
assert tuple(column.shape) == (2,) and tuple(row.shape) == (1, 2)
assert column.tolist() == [2., 2.]
assert row.tolist() == [[3., 0.5]]
assert (row @ A).tolist() == [[6., 4.]]
print(column.tolist(), row.tolist())
```

```text
[2.0, 2.0] [[3.0, 0.5]]
```
