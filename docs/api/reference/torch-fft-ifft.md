# torch.fft.ifft

`torch.fft.ifft(*args, **kwargs)`

<!-- implementation -->

将完整频谱变回时域或空间域的复数信号。通常与 [`fft`](torch-fft-fft.md) 成对使用。若曾用 [`fftshift`](torch-fft-fftshift.md) 移动零频位置，先在相同的轴上调用 `torch.fft.ifftshift`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 按 `input`、`n`、`dim`、`norm` 的顺序传入。 |
| `**kwargs` | 关键字参数 | 无 | 可按下表名称传入，兼容层转交给 [`jittor.fft.ifft`](fft-ifft.md)。传入 `out` 会引发 `TypeError`。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 以零频开头的完整频谱。实数输入按虚部为零处理。 |
| `n` | int 或 None | `None` | 变换长度 N，默认取所选轴的长度。较短时保留前 N 项，较长时在末尾补零。显式指定时须为正整数。 |
| `dim` | int | `-1` | 变换轴，默认最后一轴。其他轴上的序列分别处理。 |
| `norm` | str 或 None | `None` | `None` 或 `"backward"` 除以 N，`"forward"` 不缩放，`"ortho"` 除以 `sqrt(N)`。 |

## 返回值与重建

返回复数张量，变换轴长度为 N，其余轴不变。输入为 `float32` 或 `complex64` 时返回 `complex64`。即使频谱的虚部全为零，恢复的信号仍可能具有非零虚部。

正逆变换使用相同的长度、轴和 `norm` 可以在舍入误差范围内恢复原信号。默认把缩放全部放在逆变换，`"forward"` 把缩放放在正变换，两者总缩放因子都是 `1/N`。

对于实信号，频谱中正负频点应互为复共轭。若只有 [`rfft`](torch-fft-rfft.md) 的单边频谱，请调用 [`irfft`](torch-fft-irfft.md) 自动补齐共轭频点。仅增大 `ifft` 的 `n` 会在末尾补零。

## 示例：沿第 0 轴还原两条常量信号

每列只有直流分量。默认归一化除以变换长度 4，因此两个信号的值分别为 2 和 3。

```python
from jittor.compat.shim import activate
activate()
import torch
import numpy as np

spectrum = torch.tensor([[8., 12.], [0., 0.], [0., 0.], [0., 0.]], device="cpu")
signal = torch.fft.ifft(spectrum, dim=0)
assert signal.sync().location() == "cpu" and tuple(signal.shape) == (4, 2)
assert signal.dtype == torch.complex64
np.testing.assert_allclose(signal.real.numpy(), [[2., 3.]] * 4, atol=1e-5)
np.testing.assert_allclose(signal.imag.numpy(), 0., atol=1e-5)
print(signal.real.tolist())
```

```text
[[2.0, 3.0], [2.0, 3.0], [2.0, 3.0], [2.0, 3.0]]
```
