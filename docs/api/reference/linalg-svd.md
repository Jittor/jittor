# jittor.linalg.svd

`jittor.linalg.svd(x, full_matrices=False, *, compute_uv=True, driver=None)`

<!-- implementation -->

对矩阵做奇异值分解。奇异值从大到小排列，可用于检查数值秩或选取低秩近似。原生接口默认使用精简分解。此时 `x = U @ diag(S) @ Vh`，其中 `Vh` 已经是右奇异向量矩阵的共轭转置。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 形状 `(..., M, N)` 的浮点或原生复数矩阵。前面的批次轴独立分解。 |
| `full_matrices` | bool | `False` | 默认各保留 `K = min(M, N)` 个左右奇异向量。`True` 补齐两侧的正交基。 |
| `compute_uv` | bool | `True` | 仅限关键字。当前实现将 `False` 报告为被忽略，仍计算并返回 `U` 和 `Vh`。只读取奇异值可用 `jt.linalg.svdvals(x)`。 |
| `driver` | str 或 None | `None` | 仅限关键字。非 `None` 的值会被报告为忽略，无法在此指定分解算法。 |

## 返回值与重构

返回具名元组，可用 `u, s, vh = jt.linalg.svd(x)` 解包，也可按字段 `.U`、`.S`、`.Vh` 读取。奇异值是非负实数。旧式 `nn.ComplexNumber` 仅返回精简分解。

| `full_matrices` | `U` | `S` | `Vh` |
|---|---|---|---|
| `False` | `(..., M, K)` | `(..., K)` | `(..., K, N)` |
| `True` | `(..., M, M)` | `(..., K)` | `(..., N, N)` |

精简模式可直接用 `(u * s.unsqueeze(-2)) @ vh` 重构整批矩阵，按列缩放即可省去构造对角矩阵。完整模式先取 `u[..., :, :K]` 和 `vh[..., :K, :]`。若只取前 `r` 个分量，同时截取 `s[..., :r]` 就得到秩至多为 `r` 的近似。

## 唯一性与梯度

对应的左右奇异向量可以同时变号，复数时还可以改变相位。重复奇异值对应的子空间有多组正交基。检查重构或比较子空间能避免依赖某一组向量。

完整分解反向时只保留前 `K` 个向量的梯度，补齐的列或行不参与。奇异值接近时，依赖单个向量的梯度可能很大。实现根据重构和正交误差估计可分辨的间距，对无法分辨的间距或接近零的奇异值跳过相应的倒数项。若损失依赖任意选取的基，即使梯度有限，也不代表该基的导数唯一。

## 示例

输入矩阵有两个正交列，长度分别为 3 和 2。先检查奇异值和重构，再保留最大奇异值，得到秩一近似。

```python
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
a = jt.array([[0., 2.], [3., 0.], [0., 0.]])
result = jt.linalg.svd(a)
u, s, vh = result
assert result.S.sync().location() == "cpu"
assert list(u.shape) == [3, 2] and list(vh.shape) == [2, 2]
np.testing.assert_allclose(s.numpy(), [3., 2.], atol=1e-6)
rebuilt = (u * s.unsqueeze(-2)) @ vh
np.testing.assert_allclose(rebuilt.numpy(), a.numpy(), atol=1e-6)
rank_one = (u[:, :1] * s[:1]) @ vh[:1, :]
np.testing.assert_allclose(rank_one.numpy(), [[0., 0.], [3., 0.], [0., 0.]], atol=1e-6)
```
