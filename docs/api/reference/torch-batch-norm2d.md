# torch.nn.BatchNorm2d

`class torch.nn.BatchNorm2d(num_features, eps=1e-05, momentum=0.1, affine=True, is_train=True, sync=True, track_running_stats=True, device=None, dtype=None)`

<!-- implementation -->

按通道归一化一批二维特征图。对形状为 `(N, C, H, W)` 的输入，每个通道在批量、高度和宽度三个轴上统计均值和方差。训练时可以同时学习每个通道的缩放与平移。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `num_features` | int | 必填 | 通道数 C，须与输入第 1 轴的长度一致。 |
| `eps` | float | `1e-05` | 开平方前加入方差的小量，防止分母为零。 |
| `momentum` | float 或 None | `0.1` | 更新累计统计量时当前批次的权重。传 `None` 时对历次批统计量等权平均。 |
| `affine` | bool | `True` | 学习长度为 C 的缩放和偏置，初值分别为 1 和 0。 |
| `is_train` | bool | `True` | 初始训练模式。后续使用 `train()` 和 `eval()` 切换。 |
| `sync` | bool | `True` | 签名沿用原生默认值。Torch 前端在省略时设为 `False`。显式传 `True` 且已初始化分布式环境时跨进程合并批统计量。 |
| `track_running_stats` | bool | `True` | 训练时更新累计统计量，评估时使用它们。关闭后两种模式都使用当前批次。 |
| `device` | str、torch.device 或 None | `None` | 参数和缓冲区的设备，默认沿用当前设置。 |
| `dtype` | torch.dtype 或 None | `None` | 浮点参数和统计量的类型，默认沿用 Torch 默认浮点类型。 |

## 调用与返回

`layer(x)` 返回同形状的浮点张量。训练时每个通道以 `m = N*H*W` 个元素计算均值和分母为 m 的方差。更新 `running_var` 时，若 m 大于 1，先将方差乘以 `m/(m-1)`。因此即使只记录了最后一批，评估输出也可能与训练不同。

相较于原生 [BatchNorm](batch-norm.md)，Torch 前端默认使用各进程本地统计量，跟踪统计量时还会保存标量 `int64` 计数器 `num_batches_tracked`。这里的 `is_train` 和 `sync` 位于 `track_running_stats` 前，建议按关键字传入后者，避免位置错位。

## 示例

一个通道含两个像素，均值为 2，训练方差为 1。把当前批权重设为 1 后，缓冲区记录的修正方差为 2。

```python
from jittor.compat.shim import activate
activate()
import torch

import numpy as np

layer = torch.nn.BatchNorm2d(1, momentum=1.0, affine=False, device="cpu")
x = torch.tensor([[[[1., 3.]]]], device="cpu")
train_y = layer(x)
assert train_y.sync().location() == "cpu" and not layer.sync
np.testing.assert_allclose(train_y.numpy(), [[[[-1., 1.]]]], atol=1e-5)
assert layer.running_mean.tolist() == [2.] and layer.running_var.tolist() == [2.]
layer.eval()
eval_y = layer(x)
np.testing.assert_allclose(eval_y.numpy(), train_y.numpy() / np.sqrt(2.), atol=1e-5)
assert layer.num_batches_tracked.item() == 1
print(layer.running_mean.tolist(), layer.running_var.tolist())
```
