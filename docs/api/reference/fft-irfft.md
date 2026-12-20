# jittor.fft.irfft

`jittor.fft.irfft(input, n=None, dim=-1, norm=None)`

<!-- implementation -->

用单边频谱重建实信号。为了还原 [rfft](fft-rfft.md) 的输入，传入正变换使用的长度和相同的 `norm`。手中若是完整频谱，使用 [ifft](fft-ifft.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | `jt.Var` | 必填 | 零频在开头的单边频谱，通常由 `rfft` 生成。 |
| `n` | int 或 None | `None` | 输出的采样点数 N，须为正整数。输入轴长为 M 时默认取 `2*(M-1)`。 |
| `dim` | int | `-1` | 变换轴，默认最后一轴。 |
| `norm` | str 或 None | `None` | `None` 或 `'backward'` 除以 N，`'forward'` 不缩放，`'ortho'` 除以 `sqrt(N)`。 |

## 返回值

返回实数 `jt.Var`。变换轴长度为 N，其他轴不变。`complex64` 输入得到 `float32`。可直接传入原生复数张量。若实部和虚部存放在一个普通浮点张量的末轴中，先用 `jt.nn.view_as_complex(pairs)` 将长度为 2 的末轴转换为复数元素。

| 输入频点数 M | 指定 n | 输出长度 | 最后一个频点 |
|---|---|---|---|
| 3 | 省略 | 4 | 奈奎斯特频率，无需镜像 |
| 3 | `5` | 5 | 正频率，需要补上共轭项 |
| 1 | `1` | 1 | 只有直流分量，省略 n 会推断出无效的长度 0 |

若 M 与 `N//2 + 1` 不同，先截短单边频谱或在末尾补零，再按共轭对称关系补齐负频率。CPU 使用矩阵计算实数结果，CUDA 上满足条件的输入可使用 cuFFT。

## 示例

五点信号只有三个单边频点，默认逆变换会得到四个采样点。显式传入 `n=5` 才能恢复原长度。

```python
import jittor as jt
import numpy as np

jt.flags.use_cuda = 0
samples = np.array([0, 1, -2, 3, 1], dtype=np.float32)
spectrum = jt.fft.rfft(jt.array(samples), norm="ortho")
short = jt.fft.irfft(spectrum, norm="ortho")
restored = jt.fft.irfft(spectrum, n=5, norm="ortho")
assert list(short.shape) == [4] and list(restored.shape) == [5]
assert str(restored.dtype) == "float32"
np.testing.assert_allclose(restored.numpy(), samples, atol=1e-5)
print(list(short.shape), list(restored.shape))
```
