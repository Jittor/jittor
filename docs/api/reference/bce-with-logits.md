# jittor.nn.BCEWithLogitsLoss

`class jittor.nn.BCEWithLogitsLoss(weight=None, pos_weight=None, size_average=True, reduction=None)`

<!-- implementation -->

直接用原始分数计算二元交叉熵。每个位置独立判断正负，可用于多标签分类和逐像素二分类。最后一层输出 logits 即可。若输入已经过 sigmoid，请改用 [BCELoss](bce.md)，避免再次将概率当作分数。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `weight` | jt.Var 或 None | `None` | 给整个逐元素损失加权，同时影响正项和负项。默认权重为 1。 |
| `pos_weight` | jt.Var 或 None | `None` | 只乘到正项上的权重。默认值对应 1。若某标签有 30 个正样本和 90 个负样本，可尝试给该标签设置 3。 |
| `size_average` | bool | `True` | 在 `reduction=None` 时选择归约方式，`True` 取均值，`False` 求和。 |
| `reduction` | str 或 None | `None` | 显式指定 `'none'`、`'sum'` 或 `'mean'` 时优先于 `size_average`。依次表示保留各项、求和或对所有元素取均值。 |

## 调用与返回

`criterion(output, target)` 返回 `jt.Var`。`output` 为浮点分数，`target` 为形状完全相同的浮点标签，取值在 `[0, 1]`。预测为 `(N, 1)` 时相应标签也要有第二维，形状不一致会引发 `ValueError`。`'none'` 保留输入形状，求和和均值都返回单个值。

设分数为 `z`，目标为 `t`，两个权重分别为 `w` 和 `q`。每项等于 `w * ((1 - t) * softplus(z) + q * t * softplus(-z))`。正项权重对 `t=0` 的位置没有影响，对软标签仅放大其中的正项。均值分母始终为元素数。

## 广播与极端分数

两个权重都应能广播到输入形状。对 `(N, C)` 可用 `(C,)` 按类别加权。对 `(N, C, H, W)` 请用 `(C, 1, 1)`，一维权重会从最右侧对齐，可能误加到宽度轴。

计算 `softplus(-z)` 时可用 `max(-z, 0) + log1p(exp(-abs(z)))` 避免指数溢出。即使 `z=-100`，正样本的未加权损失仍接近 100。输入请使用有限值。要屏蔽位置，可对有限分数设置零权重，并自行处理均值分母。

## 示例

两类的正项权重分别为 3 和 2，第二个样本的整体权重为 0.5。在零分数处，每个未加权项都是 `log(2)`。

```python
import math
import numpy as np
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
z = jt.zeros((2, 2))
t = jt.array([[1., 0.], [0., 1.]])
w = jt.array([[1.], [0.5]])
q = jt.array([3., 2.])
terms = nn.BCEWithLogitsLoss(weight=w, pos_weight=q, reduction="none")(z, t)
expected = math.log(2) * np.array([[3., 1.], [0.5, 1.]])
np.testing.assert_allclose(terms.numpy(), expected, atol=1e-6)
loss = nn.BCEWithLogitsLoss(weight=w, pos_weight=q)(z, t).sync()
assert loss.location() == "cpu"
assert abs(loss.item() - expected.mean()) < 1e-6
extreme = nn.BCEWithLogitsLoss()(jt.array([-100., 100.]), jt.array([1., 0.]))
assert abs(extreme.item() - 100.) < 1e-5
```
