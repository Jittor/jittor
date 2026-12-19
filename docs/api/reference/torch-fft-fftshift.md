# torch.fft.fftshift

`torch.fft.fftshift(*args, **kwargs)`

<!-- implementation -->

将完整频谱中的零频分量移动到所选轴的中央，使负频率排在零频之前。配合 [`fft`](torch-fft-fft.md) 绘制频谱时，可按相同顺序移动频率坐标和变换结果。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 依次传入 `input` 和可选的 `dim`。 |
| `**kwargs` | 关键字参数 | 无 | 可按名称传入下表中的参数，兼容层调用 [`jittor.fft.fftshift`](fft-fftshift.md)。当前不接受 `out`、`n` 或 `norm`。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 频率坐标、实数张量或复数频谱。 |
| `dim` | int、整数元组或 None | `None` | 选择要移动的轴，默认移动所有轴。形状为 `(B, H, W)` 的一批二维频谱可用 `(-2, -1)` 保持批次顺序。 |

## 返回值与移动规则

返回与输入同形状、同类型的张量。每个选定轴独立向右循环移动 `轴长 // 2` 个位置，元素值保持不变。只做重排，不进行傅里叶变换或缩放。

| 轴长 | 原频率编号 | 移动后的编号 |
|---|---|---|
| 4 | `[0, 1, -2, -1]` | `[-2, -1, 0, 1]` |
| 5 | `[0, 1, 2, -2, -1]` | `[-2, -1, 0, 1, 2]` |

偶数长度的奈奎斯特频点位于移动后的索引 0。奇数长度时再次调用 `fftshift` 无法恢复原序，请在 [`ifft`](torch-fft-ifft.md) 前调用 `torch.fft.ifftshift` 并使用相同的 `dim`。若输入为 [`rfft`](torch-fft-rfft.md) 的单边频谱，重排不会补齐负频率。

## 示例：同时移动频率坐标和系数

四点交替信号的能量集中在奈奎斯特频点。采样间隔为 1，居中后该频点的坐标为 `-0.5`，对应第一个系数。

```python
from jittor.compat.shim import activate
activate()
import torch
import numpy as np

x = torch.tensor([1., -1., 1., -1.], device="cpu")
freq = torch.fft.fftfreq(4, device="cpu")
centered = torch.fft.fftshift(torch.fft.fft(x), dim=-1)
axis = torch.fft.fftshift(freq, dim=-1)
assert centered.sync().location() == "cpu" and tuple(centered.shape) == (4,)
assert axis.tolist() == [-0.5, -0.25, 0., 0.25]
np.testing.assert_allclose(centered.real.numpy(), [4., 0., 0., 0.], atol=1e-5)
np.testing.assert_allclose(centered.imag.numpy(), 0., atol=1e-5)
print(axis.tolist())
```

```text
[-0.5, -0.25, 0.0, 0.25]
```
