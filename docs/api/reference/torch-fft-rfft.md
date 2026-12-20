# torch.fft.rfft

`torch.fft.rfft(*args, **kwargs)`

<!-- implementation -->

沿一个轴计算实信号的单边频谱。实信号的负频率可由对应正频率的复共轭恢复，因此只需保存从零频开始的 `N//2 + 1` 个频点。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 按 `input`、`n`、`dim`、`norm` 的顺序传入。 |
| `**kwargs` | 关键字参数 | 无 | 可按下表名称传入，兼容层转交给 [`jittor.fft.rfft`](fft-rfft.md)。传入 `out` 会引发 `TypeError`。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 实数信号。复数信号请用 [`fft`](torch-fft-fft.md) 保留全部频点。 |
| `n` | int 或 None | `None` | 变换长度 N，默认取所选轴的长度。较短时保留前 N 项，较长时在末尾补零。显式指定时须为正整数。 |
| `dim` | int | `-1` | 变换轴，默认最后一轴。其他轴上的序列分别处理。 |
| `norm` | str 或 None | `None` | `None` 或 `"backward"` 不缩放，`"forward"` 除以 N，`"ortho"` 除以 `sqrt(N)`。 |

## 返回值与频点

返回复数张量。沿 `dim` 的长度为 `N//2 + 1`，其余维度保持不变。`float32` 输入得到 `complex64`，`float64` 输入得到 `complex128`。用 `.real` 和 `.imag` 分别查看每个频点的实部和虚部。

- 第 0 项为直流分量，默认等于采样值总和。`norm="forward"` 时它等于采样均值。偶数长度的最后一项是奈奎斯特频点，其虚部理论上为零。奇数长度的最后一项通常为复数。
- 长度 6 和 7 都产生 4 个频点。用 [`rfftfreq`](torch-fft-rfftfreq.md) 计算频率或用 [`irfft`](torch-fft-irfft.md) 恢复信号时需要记住原始变换长度 N。
- CPU 通用路径即使收到复数输入，也可能只计算前一段频谱。复数信号通常不满足上述共轭对称条件，丢失的频点无法据此恢复。

## 示例：读出均值和交替分量

信号由常数 2 和幅度为 1 的正负交替分量组成。正变换除以 4 后，这两项分别出现在第 0 和第 2 个频点。

```python
from jittor.compat.shim import activate
activate()
import torch
import numpy as np

x = torch.tensor([3., 1., 3., 1.], device="cpu")
spectrum = torch.fft.rfft(x, norm="forward")
assert spectrum.sync().location() == "cpu"
assert tuple(spectrum.shape) == (3,) and spectrum.dtype == torch.complex64
np.testing.assert_allclose(spectrum.real.numpy(), [2., 0., 1.], atol=1e-5)
np.testing.assert_allclose(spectrum.imag.numpy(), 0., atol=1e-5)
print(tuple(spectrum.shape))
```

```text
(3,)
```
