# torch.nn.L1Loss

`class torch.nn.L1Loss(size_average=None, reduce=None, reduction='mean')`

<!-- implementation -->

计算预测值与目标值之间的绝对误差，默认返回平均绝对误差。每多偏离目标一个单位，单项损失就增加一个单位。用于回归时，损失与目标使用相同的量纲。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `size_average` | bool 或 None | `None` | 旧式选项。启用归约时，`False` 求和，`True` 求平均。 |
| `reduce` | bool 或 None | `None` | 旧式选项。`False` 直接保留每项损失，优先于 `size_average`。任一旧式选项不为 `None` 时会覆盖 `reduction`，省略的另一项按 `True` 处理。 |
| `reduction` | str | `'mean'` | `'none'` 保留逐元素绝对误差，`'sum'` 汇总全部误差，`'mean'` 用总和除以元素数。 |

## 调用与返回值

兼容层沿用原生 [`jittor.nn.L1Loss`](l1.md)。构造返回损失模块，调用 `criterion(prediction, target)` 返回张量。两个输入应为同设备、同形状的浮点张量。预测形状为 `(N, 1)` 时，也请将目标整理为 `(N, 1)`，避免与 `(N,)` 广播成 `(N, N)`。

- 设 `d = prediction - target`。未归约时的值为 `abs(d)`，形状与输入相同。非零误差处，单项损失对预测值的导数为 `sign(d)`。
- 求和或平均返回单值张量。对形状 `(N, D)` 的输入，平均分母为 `N * D`。如需每个样本的平均误差，可先用 `reduction='none'`，再对结果调用 `mean(dim=1)`。
- 要保留每项误差，请写 `L1Loss(reduction='none')`。直接把字符串放在第一个位置会传给 `size_average`。若希望小误差区域的梯度平滑趋近零，参见 [`SmoothL1Loss`](torch-smooth-l1-loss.md)。

## 示例：按样本汇总绝对误差

两条记录各有两个观测值。每条记录的平均绝对误差分别为 1 和 3，全部四个元素的平均值为 2。

```python
from jittor.compat.shim import activate
activate()
import torch

pred = torch.tensor([[1., 2.], [6., 1.]], device="cpu")
target = torch.tensor([[1., 4.], [2., 3.]], device="cpu")
terms = torch.nn.L1Loss(reduction="none")(pred, target)
assert terms.sync().location() == "cpu" and tuple(terms.shape) == (2, 2)
assert terms.tolist() == [[0., 2.], [4., 2.]]
per_sample = terms.mean(dim=1)
assert per_sample.tolist() == [1., 3.]
assert torch.nn.L1Loss()(pred, target).item() == 2.
assert torch.nn.L1Loss(reduction="sum")(pred, target).item() == 8.
print(per_sample.tolist())
```

```text
[1.0, 3.0]
```
