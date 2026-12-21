# jittor.nn.BatchNorm

`class jittor.nn.BatchNorm(num_features, eps=1e-05, momentum=0.1, affine=True, is_train=True, sync=True, track_running_stats=True, device=None, dtype=None)`

<!-- implementation -->

对每个通道分别归一化。卷积输出形状为 `(N, C, H, W)` 时，用 `nn.BatchNorm(C)`。训练时，同一通道内所有图片、所有像素共享一组均值和方差。评估时默认使用训练期间积累的统计量，单张图片的结果不受同批其他图片影响。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `num_features` | int | 必填 | 通道数 `C`，必须等于 `x.shape[1]`。 |
| `eps` | float | `1e-05` | 开平方前加到方差上的小正数，避免常量通道出现零分母。 |
| `momentum` | float 或 None | `0.1` | 本批统计量在更新中的权重。设为 `None` 时对历次批统计量等权平均。 |
| `affine` | bool | `True` | 学习每通道的缩放和偏置。关闭时使用常数 `1.0` 和 `0.0`。 |
| `is_train` | bool | `True` | 初始训练模式。以后用 `train()` 和 `eval()` 切换。 |
| `sync` | bool | `True` | 分布式环境初始化后，计算批统计量时按各进程实际元素数合并。设为 `False` 时各进程独立统计。 |
| `track_running_stats` | bool | `True` | 训练时更新累计统计量，评估时读取。关闭后两种模式都按当前批次归一化，缓冲区不再更新。 |
| `device` | 设备描述或 None | `None` | 原生构造函数接受但未使用此参数。需要移动参数和缓冲区时调用 `layer.to(device=...)`。 |
| `dtype` | 数据类型或 None | `None` | 原生构造函数以 FP32 初始化浮点参数和统计量，忽略此选项。转换时调用 `layer.to(dtype=...)`。 |

## 调用与返回

`layer(x) → jt.Var`。输入为形状 `(N, C, ...)` 的浮点张量，输出形状相同。对 `(N, C)` 输入，每列沿批量轴计算统计量。对 `(N, C, L)` 输入，每个通道统计 `N × L` 个值。输入维数少于 2 或第 1 轴的大小与 `num_features` 不符会抛出 `jt.JittorShapeError`。对于 `(N, L, C)` 序列，先交换后两轴，归一化后再换回来。

每个通道的输出为 `weight * (x - mean) / sqrt(var + eps) + bias`。启用 `affine` 时，`weight` 和 `bias` 都是形状为 `(C,)` 的可学习参数，分别初始化为全 1 和全 0。

## 训练与评估的统计量

- 训练时，用本批每通道 `m` 个值的平均平方偏差作为方差，分母为 `m`。更新 `running_var` 前，若 `m > 1`，先把这个方差乘以 `m / (m - 1)`。
- `running_mean` 和 `running_var` 是形状为 `(C,)` 的缓冲区，初值分别为全 0 和全 1。更新公式为 `new = old + a * (batch - old)`，其中 `a` 为 `momentum`。若设为 `None`，第 `k` 批使用 `a = 1 / k`。
- 默认情况下，`eval()` 后直接使用两个缓冲区，停止更新。保存模型时这两个缓冲区随 `state_dict()` 导出。批次计数 `num_batches_tracked` 仅在启用统计跟踪且 `momentum=None` 时随模型保存。恢复模型后仍需显式切换到评估模式。

## 示例

两列的均值分别是 2 和 4，训练时使用的方差分别是 1 和 4。设 `momentum=1.0`，让缓冲区只记录这一批。修正后的方差分别为 2 和 8，所以同一输入在评估时的输出幅度约为训练时的 `1 / sqrt(2)`。

```python
import numpy as np
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
layer = nn.BatchNorm(2, momentum=1.0, affine=False)
x = jt.array([[1.0, 6.0], [3.0, 2.0]])
y = layer(x).sync()
assert y.location() == "cpu"
assert list(y.shape) == [2, 2]
signs = np.array([[-1.0, 1.0], [1.0, -1.0]])
np.testing.assert_allclose(y.numpy(), signs, atol=1e-5)
assert layer.running_mean.tolist() == [2.0, 4.0]
assert layer.running_var.tolist() == [2.0, 8.0]

layer.eval()
z = layer(x).sync()
np.testing.assert_allclose(z.numpy(), signs / np.sqrt(2), atol=1e-5)
assert layer.num_batches_tracked.item() == 1
print(layer.running_mean.tolist(), layer.running_var.tolist())
```

输出依次为累计均值和累计方差。

```text
[2.0, 4.0] [2.0, 8.0]
```

若希望每个词只用自己的特征归一化，参阅 [LayerNorm](layer-norm.md)。模式切换和状态恢复见 [Module](module.md)。
