# jittor.nn.Conv

`class jittor.nn.Conv(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros', device=None, dtype=None)`

<!-- implementation -->

用一组可学习的二维卷积核在图像或特征图上滑动，提取局部特征。`nn.Conv2d` 是 `nn.Conv` 的别名，两者指向同一个类。要在 RGB 图像上提取 16 种特征并保持高宽，可用 `nn.Conv(3, 16, 3, padding=1)`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `in_channels` | int | 必填 | 输入通道数，必须为正并与输入的通道轴长度相等。 |
| `out_channels` | int | 必填 | 输出通道数，必须为正。每个输出通道有一个卷积核。 |
| `kernel_size` | int 或整数对 | 必填 | 核的高和宽，均为正。单个整数表示正方形核。 |
| `stride` | int 或整数对 | `1` | 每次沿高、宽移动的距离，均为正。增大步幅会减少采样位置。 |
| `padding` | int、整数对或 str | `0` | 非负的单侧填充量。`(1, 2)` 表示上下各填 1、左右各填 2。也可取 `'valid'` 或 `'same'`。 |
| `dilation` | int 或整数对 | `1` | 相邻核元素在输入上的采样间隔，均为正。间隔为 2 时，每两个采样点之间跳过一个位置。 |
| `groups` | int | `1` | 正整数，必须同时整除输入和输出通道数。每组独立计算。 |
| `bias` | bool | `True` | 每个输出通道学习一个偏置，在所有空间位置共享。关闭后 `layer.bias` 为 `None`。 |
| `padding_mode` | str | `'zeros'` | 边界填零、镜像、复制边缘或循环取值，分别为 `'zeros'`、`'reflect'`、`'replicate'`、`'circular'`。 |
| `device` | 设备标识或 None | `None` | 兼容参数。原生构造函数使用当前设备上下文，未用此参数选择设备。 |
| `dtype` | 数据类型或 None | `None` | 兼容参数。原生构造函数按 `"float"` 初始化权重和偏置，未用此参数转换类型。 |

## 调用与返回

`layer(x) → jt.Var`。批量输入 `(N, C_in, H, W)` 返回 `(N, C_out, H_out, W_out)`。单张图像也可以省略批量轴，输入 `(C_in, H, W)` 得到 `(C_out, H_out, W_out)`。若数据为 `(N, H, W, C)`，先用 `x.transpose(0, 3, 1, 2)` 调整轴顺序。

对于每个空间轴，设输入长度为 `L`，核长为 `K`，采样间隔为 `D`，步幅为 `S`，两端填充量分别为 `A` 和 `B`。核覆盖的长度为 `E = D * (K - 1) + 1`，能放下的完整窗口数为 `floor((L + A + B - E) / S) + 1`。若填充后仍放不下一个窗口，调用会报形状错误。

- `'valid'` 两端均不填充。
- `'same'` 要求两个步幅都为 1。两端合计填充 `E - 1`，总量为奇数时多出的位置放在下侧或右侧。

## 通道如何参与计算

每个输出值等于窗口内各采样值和对应权重的乘积之和，再加可选偏置。核按存储顺序与窗口对齐，不做翻转。`weight` 形状为 `(C_out, C_in // groups, K_h, K_w)`，`bias` 启用时形状为 `(C_out,)`。定义 `F = (C_in // groups) * K_h * K_w`，两者从 `[-1/sqrt(F), 1/sqrt(F)]` 均匀初始化。

`groups=1` 时每个输出通道都读取全部输入通道。`groups=C_in=C_out` 时每个通道各用一个核，互不混合。若还需要融合通道，可以再接一个 `groups=1` 的 `1×1` 卷积。

## 示例

第一通道做相邻列之差，第二通道做相邻列之和。宽度从 3 变成 2，两个通道各自计算。

```python
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
assert nn.Conv2d is nn.Conv
layer = nn.Conv(2, 2, (1, 2), groups=2, bias=False)
layer.weight.assign(jt.array([[[[-1., 1.]]], [[[1., 1.]]]]))
x = jt.array([[[[1., 4., 9.]], [[2., 5., 8.]]]])
y = layer(x).sync()
assert y.location() == "cpu"
assert list(y.shape) == [1, 2, 1, 2]
assert y.tolist() == [[[[3., 5.]], [[7., 13.]]]]
print(y.tolist())
```

预期输出

```text
[[[[3.0, 5.0]], [[7.0, 13.0]]]]
```

## 相关接口

已有核与偏置时可用[函数式接口](../functional.md)中的 `nn.conv2d`。需要把特征图送入[线性层](linear.md)时，先确定要保留哪些空间位置，再池化或展平。
