# jittor.nn.smooth_l1_loss

`jittor.nn.smooth_l1_loss(y_true, y_pred, reduction='mean', beta=1.0)`

<!-- implementation -->

回归任务中的平滑绝对误差。小误差使用二次函数，让接近正确值时的梯度平滑减小。大误差使用线性函数，让单个离群点的梯度幅度保持有界。常用于预测边界框坐标。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `y_true` | jt.Var | 必填 | 浮点真实值，例如形状 `(N, 4)` 的边界框坐标。 |
| `y_pred` | jt.Var | 必填 | 与真实值形状相同的浮点预测值。 |
| `reduction` | str | `'mean'` | `'none'` 保留逐元素损失，`'sum'` 求和，`'mean'` 对所有元素取均值。 |
| `beta` | float | `1.0` | 从二次区间过渡到线性区间的误差幅度，与预测值单位相同。零表示使用绝对误差，负数引发 `RuntimeError`。 |

## 计算与返回

设 `d = y_pred - y_true`，`a = abs(d)`。当 `beta > 0` 时，各项按下表计算。

| 条件 | 逐元素损失 | 对预测值的导数 |
|---|---|---|
| `a < beta` | `0.5 * a * (a / beta)` | `d / beta` |
| `a >= beta` | `a - 0.5 * beta` | `sign(d)` |

在分界点处损失为 `beta / 2`，两侧斜率相同。`beta=0` 时直接使用 [L1Loss](l1.md) 的计算规则。对于正阈值，`nn.huber_loss` 设置 `delta=beta` 后的损失等于这里的结果乘以 `beta`。

返回 `jt.Var`。`'none'` 保留输入形状，可用于按坐标加权，其余模式返回单个值。输入为 `(N, 4)` 时默认均值除以 `4 * N`。如需屏蔽无效框，先保留各项，乘以形状为 `(N, 1)` 的掩码，再除以有效框数的四倍，确保分母大于零。

## 示例

阈值为 2 时，幅度 1、2、4 分别落在二次区间、分界点和线性区间。再将阈值设为 0 验证与绝对误差一致。

```python
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
truth = jt.zeros((1, 4))
pred = jt.array([[0., -1., 2., 4.]])
terms = nn.smooth_l1_loss(truth, pred, reduction="none", beta=2.)
loss = nn.smooth_l1_loss(truth, pred, beta=2.).sync()
assert loss.location() == "cpu"
assert terms.tolist() == [[0., 0.25, 1., 3.]]
assert loss.item() == 4.25 / 4
absolute = nn.smooth_l1_loss(truth, pred, reduction="sum", beta=0.)
assert absolute.item() == 7.
assert absolute.item() == nn.L1Loss(reduction="sum")(pred, truth).item()
```
