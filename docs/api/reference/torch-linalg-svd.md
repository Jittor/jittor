# torch.linalg.svd

`torch.linalg.svd(*args, **kwargs)`

<!-- implementation -->

将矩阵分解为左奇异向量、奇异值和右奇异向量的共轭转置。奇异值描述各方向上的伸缩程度。可用它们估计[矩阵的数值秩](torch-linalg-matrix-rank.md)，也可以只保留最大的几个奇异值及其对应向量来近似原矩阵。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 用第一个位置传入矩阵。兼容层自动补入 `full_matrices` 关键字，使用第二个位置传入该选项会导致重复赋值。 |
| `**kwargs` | 关键字参数 | 无 | 接受下表中的名称。当前没有 `out` 参数。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 形状 `(..., m, n)` 的浮点或复数张量。可用 `input=` 指定第一个参数，原生名称为 `x`。 |
| `full_matrices` | bool | `True` | 兼容层默认返回完整的正交或酉矩阵。设为 `False` 得到精简分解，这也是原生 [`jittor.linalg.svd`](linalg-svd.md) 的默认行为。 |
| `compute_uv` | bool | `True` | 原生扩展选项。即使设为 `False` 仍计算并返回向量。只需奇异值可调用 `torch.linalg.svdvals(input)`。 |
| `driver` | str 或 None | `None` | 当前由底层库选择算法，传入名称不会切换求解器。 |

## 返回值与重建

返回具名元组 `(U, S, Vh)`。记 `k = min(m, n)`，前导批次维度保持不变。

| 字段 | 完整分解 | 精简分解 | 含义 |
|---|---|---|---|
| `U` | `(..., m, m)` | `(..., m, k)` | 每一列为一个左奇异向量。 |
| `S` | `(..., k)` | `(..., k)` | 按降序排列的非负实数奇异值，即使输入是复数。 |
| `Vh` | `(..., n, n)` | `(..., k, n)` | 右奇异向量矩阵的共轭转置，重建时直接使用。 |

精简分解可用 `(U * S.unsqueeze(-2)) @ Vh` 重建输入。完整分解先取 `U[..., :, :k]` 和 `Vh[..., :k, :]`。反向计算也只使用这部分向量。奇异向量的符号或复相位不唯一，重复奇异值对应的子空间还允许不同基。对照计算结果时，可检查奇异值和重建误差。

## 示例：重建一个三行两列的矩阵

两列互相正交，长度分别为 3 和 2。完整分解的左因子有三列，精简分解保留两列。

```python
from jittor.compat.shim import activate
activate()
import torch

A = torch.tensor([[3., 0.], [0., 0.], [0., 2.]], device="cpu")
full = torch.linalg.svd(A)
U, S, Vh = torch.linalg.svd(A, full_matrices=False)
assert tuple(full.U.shape) == (3, 3) and tuple(U.shape) == (3, 2)
assert tuple(Vh.shape) == (2, 2) and S.tolist() == [3., 2.]
rebuilt = (U * S.unsqueeze(-2)) @ Vh
assert rebuilt.sync().location() == "cpu"
assert (rebuilt - A).abs().max().item() < 1e-5
print(S.tolist())
```

```text
[3.0, 2.0]
```
