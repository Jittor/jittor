# torch.fft.fft

`torch.fft.fft(*args, **kwargs)`

<!-- implementation -->

沿一个轴做离散傅里叶变换，得到包含正频率和负频率的完整频谱。实信号若只需要非负频率，可用 [`rfft`](torch-fft-rfft.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 按 `input`、`n`、`dim`、`norm` 的顺序传入。 |
| `**kwargs` | 关键字参数 | 无 | 可按下表名称传入，兼容层转交给 [`jittor.fft.fft`](fft-fft.md)。传入 `out` 会引发 `TypeError`。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 实数或复数信号。例如 `(B, T)` 的每行可以表示一条信号。 |
| `n` | int 或 None | `None` | 变换长度 N，默认取所选轴的长度。较短时保留前 N 项，较长时在末尾补零。显式指定时须为正整数。 |
| `dim` | int | `-1` | 变换轴，默认最后一轴。其他轴上的序列分别处理。 |
| `norm` | str 或 None | `None` | `None` 或 `"backward"` 不缩放，`"forward"` 除以 N，`"ortho"` 除以 `sqrt(N)`。 |

## 返回值、频率顺序与开销

返回复数张量，变换轴长度为 N，其他轴不变。`float32` 或 `complex64` 输入得到 `complex64`，`float64` 或 `complex128` 输入得到 `complex128`。 CPU `float16` 和所有 `bfloat16` 输入会被拒绝。CUDA `float16` 需要 PyTorch `complex32`，Jittor 尚未提供该 dtype，因此抛出 `NotImplementedError`。用 `.real` 和 `.imag` 分别读取实部和虚部。

索引 0 为直流分量，默认等于变换前 N 项的总和。长度为 4 时，频点依次对应频率编号 `[0, 1, -2, -1]`。显示频谱可用 [`fftshift`](torch-fft-fftshift.md) 居中。直接重建时将原始频谱交给 [`ifft`](torch-fft-ifft.md)，沿用相同的 `norm`。`norm` 只接受 `None`、`"backward"`、`"forward"` 或 `"ortho"`，其他值会抛出 `RuntimeError`。

CPU 使用正弦和余弦矩阵计算变换，矩阵元素数随 N 的平方增长。较长的序列需要留意内存用量。

## 示例：从第二个采样点产生相位变化

将长度为 2 的序列补零至 4 点。`norm="ortho"` 将每个系数除以 2，得到 `[1, -i, -1, i]`。

```python
from jittor.compat.shim import activate
activate()
import torch
import numpy as np

x = torch.tensor([0., 2.], dtype=torch.float32, device="cpu")
y = torch.fft.fft(input=x, n=4, norm="ortho")
assert y.sync().location() == "cpu" and tuple(y.shape) == (4,)
assert y.dtype == torch.complex64
np.testing.assert_allclose(y.real.numpy(), [1, 0, -1, 0], atol=1e-5)
np.testing.assert_allclose(y.imag.numpy(), [0, -1, 0, 1], atol=1e-5)
print(tuple(y.shape))
```

```text
(4,)
```
