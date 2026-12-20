# jittor.fft

[返回目录](index.md) · [English](fft.en.md)

时域与频域之间的变换。

原生教程演示如何[从波形中滤除干扰](../tutorials/spectral_filtering.md)。

| 用途 | 接口 |
|---|---|
| 从实数信号计算单边复数频谱 | [`jittor.fft.rfft`](reference/fft-rfft.md) |
| 根据采样间隔生成频率坐标 | [`jittor.fft.rfftfreq`](reference/fft-rfftfreq.md) |
| 指定原信号长度，恢复奇数或偶数个样本 | [`jittor.fft.irfft`](reference/fft-irfft.md) |
| 保留正频率和负频率 | [`jittor.fft.fft`](reference/fft-fft.md) |
| 将完整频谱变回时域信号 | [`jittor.fft.ifft`](reference/fft-ifft.md) |
| 将零频率移到中间，便于观察完整频谱 | [`jittor.fft.fftshift`](reference/fft-fftshift.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/fft-rfft
reference/fft-rfftfreq
reference/fft-irfft
reference/fft-fft
reference/fft-ifft
reference/fft-fftshift
```
-->

:::{apilist} jittor.fft
:::
