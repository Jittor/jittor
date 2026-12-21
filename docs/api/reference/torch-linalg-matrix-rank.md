# torch.linalg.matrix_rank

`torch.linalg.matrix_rank(*args, **kwargs)`

<!-- implementation -->

估计一个矩阵或一批矩阵的数值秩。对每个矩阵，统计严格大于阈值的奇异值个数。阈值决定微小的非零方向是否计入秩，处理近似线性相关的数据时尤其重要。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 按 `input`、`tol`、`hermitian` 的顺序传入。 |
| `**kwargs` | 关键字参数 | 无 | 兼容层将参数转交给原生 `jittor.linalg.matrix_rank`，支持下列选项。当前不接受 `atol`、`rtol` 或 `out`。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 形状 `(..., m, n)` 的矩阵。建议使用 `float32` 或 `float64`。可用 `input=` 传入，原生名称为 `x`。 |
| `tol` | float、Tensor 或 None | `None` | 非负绝对阈值。标量应用于全部矩阵，张量需能广播到批次形状。省略时逐个矩阵计算默认阈值。 |
| `hermitian` | bool | `False` | 默认用精简 [`SVD`](torch-linalg-svd.md)。若输入已知为实对称或复 Hermitian 矩阵，设为 `True` 可改为统计特征值的绝对值。此时非方阵会引发 `ValueError`。 |

## 返回值与阈值

返回形状为 `input.shape[:-2]` 的整数张量，每个矩阵对应一个介于 0 和 `min(m, n)` 之间的秩。对单个矩阵可用 `.item()` 读取数值。计数是离散操作，没有可用于训练的梯度。

默认阈值为 `最大奇异值 * max(m, n) * eps`，其中 `eps` 为输入精度对应的机器精度。整体缩放矩阵时，默认阈值也会随之缩放。显式传入 `tol` 时直接使用该绝对值，恰好等于它的奇异值不计入秩。需要相对阈值时可先取得奇异值，再按所需比例与最大奇异值比较。

## 示例：将小于或等于阈值的方向排除

两个对角矩阵的较小奇异值分别为 0.25 和 0.5。使用阈值 0.25 时，只有第一个矩阵的秩发生变化。

```python
from jittor.compat.shim import activate
activate()
import torch

A = torch.tensor([[[2., 0.], [0., 0.25]],
                  [[2., 0.], [0., 0.5]]], device="cpu")
default = torch.linalg.matrix_rank(A)
filtered = torch.linalg.matrix_rank(A, tol=0.25)
assert filtered.sync().location() == "cpu" and tuple(filtered.shape) == (2,)
assert default.tolist() == [2, 2]
assert filtered.tolist() == [1, 2]
print(default.tolist(), filtered.tolist())
```

```text
[2, 2] [1, 2]
```
