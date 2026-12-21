# torch.linalg

[返回目录](index.md) · [English](torch-math.en.md)

线性代数、频域、特殊函数和概率。

以下列出 Jittor 的 [Torch 兼容层](../compatibility/torch.md) 提供的入口。整体为部分支持，参数、设备和执行方式可能与 PyTorch 不同。

原生教程演示如何[用 QR 分解拟合直线](../tutorials/least_squares.md)。用 Torch 接口迁移时请检查下表中的参数和返回值。

| 用途 | 接口 |
|---|---|
| 求解方阵线性方程组 | [`torch.linalg.solve`](reference/torch-linalg-solve.md) |
| 拟合观测并读取残差、秩和奇异值 | [`torch.linalg.lstsq`](reference/torch-linalg-lstsq.md) |
| 查看批量分解中每个矩阵的状态 | [`torch.linalg.cholesky_ex`](reference/torch-linalg-cholesky-ex.md) |
| 按奇异值或特征值估计数值秩 | [`torch.linalg.matrix_rank`](reference/torch-linalg-matrix-rank.md) |
| 分解矩阵，观察各方向的尺度 | [`torch.linalg.svd`](reference/torch-linalg-svd.md) |
| 按指定轴求向量长度 | [`torch.linalg.vector_norm`](reference/torch-linalg-vector-norm.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-linalg-solve
reference/torch-linalg-lstsq
reference/torch-linalg-cholesky-ex
reference/torch-linalg-matrix-rank
reference/torch-linalg-svd
reference/torch-linalg-vector-norm
```
-->

:::{apilist} torch.linalg
:::

## torch.fft

原生教程演示如何[从波形中滤除干扰](../tutorials/spectral_filtering.md)。用 Torch 接口迁移时请检查下表中的参数和返回值。

| 用途 | 接口 |
|---|---|
| 从实数信号计算单边复数频谱 | [`torch.fft.rfft`](reference/torch-fft-rfft.md) |
| 根据采样间隔生成频率坐标 | [`torch.fft.rfftfreq`](reference/torch-fft-rfftfreq.md) |
| 指定原信号长度，恢复奇数或偶数个样本 | [`torch.fft.irfft`](reference/torch-fft-irfft.md) |
| 保留正频率和负频率 | [`torch.fft.fft`](reference/torch-fft-fft.md) |
| 将完整频谱变回时域信号 | [`torch.fft.ifft`](reference/torch-fft-ifft.md) |
| 将零频率移到中间，便于观察完整频谱 | [`torch.fft.fftshift`](reference/torch-fft-fftshift.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-fft-rfft
reference/torch-fft-rfftfreq
reference/torch-fft-irfft
reference/torch-fft-fft
reference/torch-fft-ifft
reference/torch-fft-fftshift
```
-->

:::{apilist} torch.fft
:::

## torch.special

:::{apilist} torch.special
:::

## torch.distributions

:::{apilist} torch.distributions
:::
