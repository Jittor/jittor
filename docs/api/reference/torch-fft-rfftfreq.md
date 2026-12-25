# torch.fft.rfftfreq

`torch.fft.rfftfreq(*args, **kwargs)`

<!-- implementation -->

为 [`rfft`](torch-fft-rfft.md) 的每个频点生成频率坐标。只需知道变换长度和采样间隔，不需要信号本身。若采样间隔以秒为单位，返回的频率以赫兹为单位。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 依次接受变换长度 `n` 和采样间隔 `d`。 |
| `**kwargs` | 关键字参数 | 无 | 接受下表中的名称。兼容层处理 `device` 后把其余选项交给 [`jittor.fft.rfftfreq`](fft-rfftfreq.md)。未知关键字引发 `TypeError`。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `n` | int | 必填 | 正变换的采样点数，取正整数。若正变换做了补零或截短，使用调整后的长度。 |
| `d` | float | `1.0` | 相邻采样点间隔，通常取正数。采样率为 `fs` 时传 `1/fs`。 |
| `out` | Tensor 或 None | `None` | 仅限关键字。当前不支持写入输出缓冲区，传入张量默认引发 `NotImplementedError`。 |
| `dtype` | torch.dtype 或 None | `None` | 仅限关键字。默认创建 `torch.float32`，可指定 `torch.float16`、`torch.float32` 或 `torch.float64`。 |
| `device` | str、torch.device 或 None | `None` | 仅限关键字。兼容层将此参数用于创建结果的设备上下文。省略时沿用前端默认设置。 |
| `requires_grad` | bool | `False` | 仅限关键字。设为 `True` 时对结果启用梯度。坐标由 NumPy 生成，无法通过该结果对 Python 参数 `d` 求导。 |

## 返回值与频率间隔

返回一维实数张量，长度为 `n//2 + 1`。索引 `k` 的频率为 `k/(n*d)`，与正变换的归一化方式无关。对正间隔，偶数长度包含正的奈奎斯特频率 `1/(2*d)`，奇数长度的最后一个频点低于这个值。

## 示例：为补零后的信号标注频率

以每秒 12 次的速率采集 4 个样本，补零至 6 点后，频率间隔为 2 Hz。生成坐标时传入 6，单边频谱实际长度是 4。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([1., 0., -1., 0.], device="cpu")
bins = torch.fft.rfft(x, n=6)
hz = torch.fft.rfftfreq(6, d=1/12, dtype=torch.float64, device="cpu")
assert hz.sync().location() == "cpu" and hz.dtype == torch.float64
assert tuple(hz.shape) == tuple(bins.shape) == (4,)
assert hz.tolist() == [0., 2., 4., 6.]
print(hz.tolist())
```

```text
[0.0, 2.0, 4.0, 6.0]
```
