# torch.nn.Conv2d

`class torch.nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros', device=None, dtype=None)`

<!-- implementation -->

在图像上滑动一组可学习的二维卷积核。每个输出通道使用自己的核，在所有空间位置共享权重。输入采用通道在前的布局，图像批次通常为 `(N, C, H, W)`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `in_channels` | int | 必填 | 输入通道数，须为正数并与输入的 C 一致。 |
| `out_channels` | int | 必填 | 输出通道数，也是卷积核的数量，须为正数。 |
| `kernel_size` | int 或二元组 | 必填 | 核的高度和宽度。单个正整数表示正方形。 |
| `stride` | int 或二元组 | `1` | 沿高、宽滑动的步长，两者均须为正。 |
| `padding` | int、二元组或 str | `0` | 数值指定每侧的非负填充量。`'valid'` 不填充，`'same'` 保留空间大小且要求步长为 1。 |
| `dilation` | int 或二元组 | `1` | 核内相邻采样点的间距，须为正数。 |
| `groups` | int | `1` | 独立的通道分组数，必须是输入、输出通道数的正公约数。 |
| `bias` | bool | `True` | 是否为每个输出通道添加一个可训练偏置。 |
| `padding_mode` | str | `'zeros'` | 边界填充方式，可选 `'zeros'`、`'reflect'`、`'replicate'`、`'circular'`。 |
| `device` | str、torch.device 或 None | `None` | 参数设备，默认沿用当前设置。 |
| `dtype` | torch.dtype 或 None | `None` | 参数的浮点类型，默认沿用 Torch 默认浮点类型。 |

## 调用与返回

`layer(x)` 返回 `(N, out_channels, Hout, Wout)` 的张量。单张 `(C, H, W)` 图像的输出也省略批量轴。对数值填充，输入长度 L、核大小 K、步长 S、每侧填充 P、间距 D 对应的输出长度为 `(L + 2*P - D*(K-1) - 1) // S + 1`。对高、宽分别计算，两者都应为正。

`weight` 形状为 `(out_channels, in_channels // groups, Kh, Kw)`，偏置长度为 `out_channels`。兼容层沿用原生 [Conv](conv.md) 的计算，并在构造时为参数应用 Torch 的设备、类型设置。通常应让输入与权重的类型和设备一致。

## 示例

用宽度为 2 的核计算右侧像素减去左侧像素。每行的三个数产生两个差值。

```python
from jittor.compat.shim import activate
activate()
import torch

layer = torch.nn.Conv2d(1, 1, (1, 2), bias=False, device="cpu")
with torch.no_grad():
    layer.weight.copy_(torch.tensor([[[[-1., 1.]]]], device="cpu"))
x = torch.tensor([[[[1., 3., 7.], [4., 3., 1.]]]], device="cpu")
y = layer(x)
assert y.sync().location() == "cpu"
assert tuple(y.shape) == (1, 1, 2, 2)
assert y.detach().tolist() == [[[[2., 4.], [-1., -2.]]]]
print(y.detach().tolist())
```
