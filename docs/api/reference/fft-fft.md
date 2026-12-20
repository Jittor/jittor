# jittor.fft.fft

`jittor.fft.fft(input, n=None, dim=-1, norm=None)`

<!-- implementation -->

沿一个轴计算离散傅里叶变换，保留完整频谱。若输入是实信号且只需要非负频率，可以使用 [rfft](fft-rfft.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | `jt.Var` | 必填 | 实数或复数信号，其他轴上的各条序列分别变换。 |
| `n` | int 或 None | `None` | 变换长度 N，须为正整数。默认使用所选轴的长度。较短时截取前 N 项，较长时在末尾补零。 |
| `dim` | int | `-1` | 变换轴，默认最后一轴。 |
| `norm` | str 或 None | `None` | `None` 或 `'backward'` 不缩放，`'forward'` 除以 N，`'ortho'` 除以 `sqrt(N)`。 |

## 返回值

返回原生复数 `jt.Var`。输出在 `dim` 轴上有 N 个频点，其余轴保持输入形状。FP32 或 `complex64` 输入得到 `complex64`。直接读取 `y.real` 和 `y.imag` 即可获得两个同形状的实数张量。若要将实部与虚部放到新增的末轴上，调用 `jt.nn.view_as_real(y)`。

第 0 项为直流分量。按频率从负到正显示时，可用 [fftshift](fft-fftshift.md) 移动零频位置。原始输出可直接交给 [ifft](fft-ifft.md)，两次变换保持相同的长度、轴和归一化方式。

CPU 路径使用正弦和余弦矩阵做乘法，矩阵大小随 N 的平方增长。CUDA 上满足条件的输入可使用 cuFFT。函数依据输入选择计算路径。

## 示例

将两列分别看作信号，沿第 0 轴从 3 个点补零至 4 个点。默认情况下 `dim=-1` 会沿每一行变换，因此这里显式指定 `dim=0`。

```python
import jittor as jt
import numpy as np

jt.flags.use_cuda = 0
samples = np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
y = jt.fft.fft(jt.array(samples), n=4, dim=0, norm="ortho")
expected = np.fft.fft(samples, n=4, axis=0, norm="ortho")
assert list(y.shape) == [4, 2] and str(y.dtype) == "complex64"
np.testing.assert_allclose(y.real.numpy(), expected.real, atol=1e-5)
np.testing.assert_allclose(y.imag.numpy(), expected.imag, atol=1e-5)
print(list(y.shape))
```
