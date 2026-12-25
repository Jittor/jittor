# torch.nn.SmoothL1Loss

`class torch.nn.SmoothL1Loss(*args, **kwargs)`

<!-- implementation -->

按误差大小在二次损失与线性损失之间平滑过渡。适用于坐标回归等任务，接近目标时梯度随误差减小，远离目标时单项梯度的绝对值上限为 1。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 仅第一个位置映射到 `reduction`。其余位置被忽略，要调整 `beta` 必须用关键字。 |
| `**kwargs` | 关键字参数 | 无 | 在计算时传给 `torch.nn.functional.smooth_l1_loss`。位置参数与关键字重复时取位置参数。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `reduction` | str | `'mean'` | `'none'` 保留逐元素损失，`'sum'` 求和，`'mean'` 对全部元素取平均。 |
| `beta` | float | `1.0` | 二次区间的宽度由此阈值决定。为零时改用 [`L1Loss`](torch-l1-loss.md)，负值在计算时引发 `RuntimeError`。 |
| `size_average` | bool 或 None | `None` | 旧式选项。归约时，`True` 求平均，`False` 求和。 |
| `reduce` | bool 或 None | `None` | 旧式选项。`False` 关闭归约。任一旧式选项不为 `None` 时，两者覆盖 `reduction`，未设置的另一项按 `True` 处理。 |

## 调用与返回值

构造返回损失模块。用两个同形状浮点张量调用 `criterion(prediction, target)`。设 `d = abs(prediction - target)`，当 `beta > 0` 时，按以下规则计算每项损失。

- `d < beta` 时为 `0.5 * d**2 / beta`。
- `d >= beta` 时为 `d - 0.5 * beta`，在边界上两段的值和斜率相同。

未归约结果为同形状张量，求和或平均返回单值张量。兼容层将旧式选项转换成归约方式，再调用原生 [`jittor.nn.smooth_l1_loss`](smooth-l1-loss.md)。固定小误差时，增大 `beta` 会降低二次段的损失和梯度。

## 示例：检查阈值两侧和边界

设 `beta=2`，误差绝对值分别为 1、2 和 4。将阈值调到 0 后，直接得到三个绝对误差。

```python
from jittor.compat.shim import activate
activate()
import torch

pred = torch.tensor([-1., 2., 4.], device="cpu")
target = torch.tensor([0., 0., 0.], device="cpu")
terms = torch.nn.SmoothL1Loss(beta=2., reduction="none")(pred, target)
assert terms.sync().location() == "cpu" and tuple(terms.shape) == (3,)
assert terms.tolist() == [0.25, 1., 3.]
assert torch.nn.SmoothL1Loss(beta=2., reduction="sum")(pred, target).item() == 4.25
absolute = torch.nn.SmoothL1Loss(beta=0., reduction="none")(pred, target)
assert absolute.tolist() == [1., 2., 4.]
print(terms.tolist(), absolute.tolist())
```

```text
[0.25, 1.0, 3.0] [1.0, 2.0, 4.0]
```
