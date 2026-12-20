# jittor.fft.ifft

`jittor.fft.ifft(input, n=None, dim=-1, norm=None)`

<!-- implementation -->

将完整频谱变回时域或空间域信号。通常将 [fft](fft-fft.md) 的结果直接作为输入，并沿用同一个 `norm`。若频谱经过居中处理，先在相同的轴上调用 `jt.fft.ifftshift`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | `jt.Var` | 必填 | 零频在开头的完整频谱。实数输入按虚部为零处理。 |
| `n` | int 或 None | `None` | 变换长度 N，须为正整数。默认使用所选轴的长度。较短时截取前 N 项，较长时在末尾补零。 |
| `dim` | int | `-1` | 变换轴，默认最后一轴。 |
| `norm` | str 或 None | `None` | `None` 或 `'backward'` 除以 N，`'forward'` 不缩放，`'ortho'` 除以 `sqrt(N)`。 |

## 返回值

返回原生复数 `jt.Var`，沿 `dim` 的长度为 N，其余轴不变。`complex64` 输入产生 `complex64` 输出，实部和虚部可通过 `y.real` 和 `y.imag` 读取。即使输入频点全为实数，输出也可能含有非零虚部。

实信号的完整频谱满足共轭对称性。若只有 [rfft](fft-rfft.md) 返回的单边频谱，应使用 [irfft](fft-irfft.md)。将 `n` 增大仅在输入末尾补零，无法自动补齐共轭频点。

CPU 使用矩阵乘法计算逆变换，CUDA 输入满足条件时可使用 cuFFT。输入若将实部和虚部存放在末轴的两个位置上，先用 `jt.nn.view_as_complex` 转成复数张量，再选择变换轴。

## 示例

长度为 4 的频谱中，只有索引 1 处的系数非零，其值为 4。默认归一化除以 4，得到依次为 1、i、−1、−i 的四个样本。

```python
import jittor as jt
import numpy as np

jt.flags.use_cuda = 0
pairs = jt.array([[0., 0.], [4., 0.], [0., 0.], [0., 0.]])
spectrum = jt.nn.view_as_complex(pairs)
y = jt.fft.ifft(spectrum)
assert list(y.shape) == [4] and str(y.dtype) == "complex64"
np.testing.assert_allclose(y.real.numpy(), [1, 0, -1, 0], atol=1e-5)
np.testing.assert_allclose(y.imag.numpy(), [0, 1, 0, -1], atol=1e-5)
print(list(spectrum.shape), list(y.shape))
```
