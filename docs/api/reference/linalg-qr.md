# jittor.linalg.qr

`jittor.linalg.qr(x, mode='reduced')`

<!-- implementation -->

把矩阵分解为 `x = Q @ R`，其中 `Q` 的列构成标准正交组，`R` 主对角线以下为零。对于行数多于列数的满列秩矩阵，精简分解给出列空间的一组标准正交基，可用于投影或最小二乘计算。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 形状 `(..., M, N)` 的浮点或原生复数矩阵。前面的批次轴保持不变。 |
| `mode` | str | `'reduced'` | `'reduced'` 精简分解，`'complete'` 完整分解，`'r'` 仅计算 `R`。其他值引发 `ValueError`。 |

## 返回值与形状

返回二元组 `(Q, R)`。设 `K = min(M, N)`。即使只要 `R`，也要用 `_, r = jt.linalg.qr(x, mode='r')` 解包。

| 模式 | `Q` | `R` |
|---|---|---|
| `'reduced'` | `(..., M, K)` | `(..., K, N)` |
| `'complete'` | `(..., M, M)` | `(..., M, N)` |
| `'r'` | 形状 `(0,)` 的空张量 | `(..., K, N)` |

对实数输入，`Q.T @ Q` 为单位矩阵。若精简模式下 `M > N`，`Q @ Q.T` 是向列空间的正交投影，通常与单位矩阵不同。复数输入将转置换成共轭转置。旧式 `nn.ComplexNumber` 仅支持精简模式。

## 数值检查与梯度

同时改变 `Q` 某列与 `R` 对应行的符号，乘积不变。请检查重构误差、列正交性和下三角是否为零，避免逐项固定分解结果的符号。

求导推荐精简模式。反向需要用 `R` 左上角的 `K × K` 三角块求解，因此前 `K` 列应线性无关。若该块接近奇异，梯度可能很大。`'r'` 模式和 `M > N` 的 `'complete'` 模式只支持前向计算，反向会引发 `RuntimeError`。

## 示例

两列分别是长度为 5 和 2 的正交向量。检查精简分解的重构和正交性，再检查只取 `R` 时的返回结构。

```python
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
a = jt.array([[3., 0.], [4., 0.], [0., 2.]])
q, r = jt.linalg.qr(a)
assert q.sync().location() == "cpu"
assert list(q.shape) == [3, 2] and list(r.shape) == [2, 2]
np.testing.assert_allclose((q @ r).numpy(), a.numpy(), atol=1e-6)
np.testing.assert_allclose((q.transpose(0, 1) @ q).numpy(), np.eye(2), atol=1e-6)
np.testing.assert_allclose(np.abs(r.numpy()), [[5., 0.], [0., 2.]], atol=1e-6)
empty, r_only = jt.linalg.qr(a, mode="r")
assert empty.numel() == 0
np.testing.assert_allclose(np.abs(r_only.numpy()), np.abs(r.numpy()), atol=1e-6)
```
