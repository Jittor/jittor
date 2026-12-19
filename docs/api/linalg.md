# jittor.linalg

[返回目录](index.md) · [English](linalg.en.md)

解线性方程、分解矩阵和计算范数。

原生教程演示如何[用 QR 分解拟合直线](../tutorials/least_squares.md)。

| 用途 | 接口 |
|---|---|
| 求解方阵线性方程组 | [`jittor.linalg.solve`](reference/linalg-solve.md) |
| 利用三角结构求解方程 | [`jittor.linalg.solve_triangular`](reference/linalg-solve-triangular.md) |
| 分解对称正定矩阵 | [`jittor.linalg.cholesky`](reference/linalg-cholesky.md) |
| 构造正交基、拟合最小二乘模型 | [`jittor.linalg.qr`](reference/linalg-qr.md) |
| 分解矩阵，观察各方向的尺度 | [`jittor.linalg.svd`](reference/linalg-svd.md) |
| 按指定轴求向量长度 | [`jittor.linalg.vector_norm`](reference/linalg-vector-norm.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/linalg-solve
reference/linalg-solve-triangular
reference/linalg-cholesky
reference/linalg-qr
reference/linalg-svd
reference/linalg-vector-norm
```
-->

:::{autopublicmodule} jittor.linalg
:::
