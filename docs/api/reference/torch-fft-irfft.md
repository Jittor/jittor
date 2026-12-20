# torch.fft.irfft

`torch.fft.irfft(*args, **kwargs)`

<!-- implementation -->

从 [`rfft`](torch-fft-rfft.md) 的单边频谱恢复实信号。正变换长度为奇数时，请显式指定 `n`，避免按偶数长度重建。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 按 `input`、`n`、`dim`、`norm` 的顺序传入。 |
| `**kwargs` | 关键字参数 | 无 | 可按下表名称传入，兼容层转交给 [`jittor.fft.irfft`](fft-irfft.md)。传入 `out` 会引发 `TypeError`。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 以零频开头的单边频谱，通常为复数张量。实数输入的虚部按零处理。 |
| `n` | int 或 None | `None` | 输出采样点数 N。单边频谱含 M 项时，默认取 `2*(M-1)`。显式指定时须为正整数。 |
| `dim` | int | `-1` | 变换轴，默认最后一轴。其他轴上的序列分别处理。 |
| `norm` | str 或 None | `None` | `None` 或 `"backward"` 除以 N，`"forward"` 不缩放，`"ortho"` 除以 `sqrt(N)`。 |

## 返回值与长度选择

返回实数张量，所选轴长度为 N，其余轴不变。`complex64` 输入对应 `float32` 输出，`complex128` 对应 `float64`。与正变换使用相同的 `dim` 和 `norm`。

| 单边频点数 | `n` | 解释 |
|---|---|---|
| 3 | 省略 | 默认按 4 点信号解释，末项是奈奎斯特频点。 |
| 3 | `5` | 按 5 点信号解释，末项有对应的负频率，需要镜像。 |
| 1 | `1` | 只有一个采样点。省略长度会推断出 0，并引发 `RuntimeError`。 |

若输入频点数与 `N//2 + 1` 不符，先截短或在末尾补零，再根据共轭对称关系补齐负频率。直流分量和偶数长度的奈奎斯特分量应是实数。完整复数频谱的逆变换请用 [`ifft`](torch-fft-ifft.md)。

## 示例：保留奇数个采样点

两条三点序列各产生两个频点。默认逆变换只能得到两个采样点，提供长度 3 可恢复两行数据。

```python
from jittor.compat.shim import activate
activate()
import torch
import numpy as np

x = torch.tensor([[0., 2., 1.], [3., -1., 4.]], device="cpu")
bins = torch.fft.rfft(x, norm="ortho")
short = torch.fft.irfft(bins, norm="ortho")
back = torch.fft.irfft(bins, n=3, norm="ortho")
assert tuple(short.shape) == (2, 2) and tuple(back.shape) == (2, 3)
assert back.sync().location() == "cpu" and back.dtype == torch.float32
np.testing.assert_allclose(back.numpy(), x.numpy(), atol=1e-5)
print(tuple(short.shape), tuple(back.shape))
```

```text
(2, 2) (2, 3)
```
