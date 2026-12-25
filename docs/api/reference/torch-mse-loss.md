# torch.nn.MSELoss

`class torch.nn.MSELoss(reduction='mean')`

<!-- implementation -->

计算连续预测值与目标值之间的平方误差。默认对所有元素取平均，得到均方误差。误差绝对值翻倍时，该项损失变为四倍。若希望误差较大时损失只线性增长，可用 [`L1Loss`](torch-l1-loss.md) 或 [`SmoothL1Loss`](torch-smooth-l1-loss.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `reduction` | str | `'mean'` | `'none'` 返回逐元素平方误差，`'sum'` 对所有元素求和，`'mean'` 求全部元素的算术平均。其他值在计算时引发 `ValueError`。 |

## 调用与返回值

构造返回一个损失模块。调用 `criterion(prediction, target)` 返回张量。两个输入应为同形状、同设备的浮点张量。兼容层沿用原生 [`jittor.nn.MSELoss`](mse-loss.md) 的签名，构造时只接受 `reduction`，不接受 `size_average`、`reduce` 或 `weight`。

设 `d = prediction - target`，元素总数为 `M`。对于形状为 `(N, C, H, W)` 的图像，`M = N * C * H * W`。默认平均会计入通道和像素数。

| 归约方式 | 结果 | 对预测值的导数 |
|---|---|---|
| `'none'` | 与输入同形状，每项为 `d**2` | 每项为 `2*d` |
| `'sum'` | 单值张量，值为 `sum(d**2)` | `2*d` |
| `'mean'` | 单值张量，值为 `sum(d**2)/M` | `2*d/M` |

## 示例：只对有效元素求平均

第四个预测值对应缺失的观测。先保留逐元素误差，再用掩码筛选并除以有效元素数。即使把无效位置的误差乘以零，直接调用 `.mean()` 仍会除以 4。此例使用有限的占位值，若缺失值为 `NaN`，应先替换再计算误差。

```python
from jittor.compat.shim import activate
activate()
import torch

pred = torch.tensor([2., 3., 4., 5.], device="cpu")
target = torch.tensor([1., 1., 3., 0.], device="cpu")
mask = torch.tensor([1., 1., 1., 0.], device="cpu")
terms = torch.nn.MSELoss(reduction="none")(pred, target)
assert terms.sync().location() == "cpu" and tuple(terms.shape) == (4,)
assert terms.tolist() == [1., 4., 1., 25.]
assert torch.nn.MSELoss()(pred, target).item() == 7.75
valid_mean = (terms * mask).sum() / mask.sum()
assert valid_mean.item() == 2.
print(valid_mean.item())
```

```text
2.0
```
