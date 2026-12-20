# jittor.fft.rfft

`jittor.fft.rfft(input, n=None, dim=-1, norm=None)`

<!-- implementation -->

沿一个轴计算实信号的离散傅里叶变换。实信号的负频率可由对应正频率取复共轭得到，因此只保存零频和正频率。需要保留复信号的全部频率时，使用 [fft](fft-fft.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | `jt.Var` | 必填 | 实数信号。复数信号请用完整频谱变换。 |
| `n` | int 或 None | `None` | 变换长度 N，须为正整数。默认使用所选轴的长度。较短时截取前 N 项，较长时在末尾补零。 |
| `dim` | int | `-1` | 变换轴，默认最后一轴。 |
| `norm` | str 或 None | `None` | `None` 或 `'backward'` 不缩放，`'forward'` 除以 N，`'ortho'` 除以 `sqrt(N)`。 |

## 返回值

返回原生复数 `jt.Var`，变换轴长度变为 `N//2 + 1`，其他轴不变。例如 `(B, 8)` 和 `(B, 9)` 默认都会得到 `(B, 5)`。FP32 输入得到 `complex64`。用 `y.real` 和 `y.imag` 读取实部和虚部，两者的形状与 `y` 相同。

第 0 项为直流分量，默认归一化下等于输入序列之和。N 为偶数时最后一项为奈奎斯特频率，理论上虚部为零。N 为奇数时最后一项仍可有非零虚部。用 [rfftfreq](fft-rfftfreq.md) 生成频率坐标，并为 [irfft](fft-irfft.md) 保留 N 和归一化方式。

CPU 使用正弦和余弦矩阵做变换，矩阵元素数随 N 的平方增长。CUDA 输入满足条件时可使用 cuFFT。

## 示例

下面在 CPU 上计算两条实信号的单边频谱，逐项核对复数值。

```python
import jittor as jt
import numpy as np

jt.flags.use_cuda = 0
samples = np.array([[1, 2, 3, 4], [0, 1, 0, -1]], dtype=np.float32)
y = jt.fft.rfft(jt.array(samples))
assert list(y.shape) == [2, 3] and str(y.dtype) == "complex64"
actual = y.real.numpy() + 1j * y.imag.numpy()
np.testing.assert_allclose(actual, np.fft.rfft(samples), atol=1e-5)
np.testing.assert_allclose(actual[:, 0], [10, 0], atol=1e-5)
print(list(y.shape))
```
