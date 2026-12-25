# jittor.nn.BCELoss

`class jittor.nn.BCELoss(weight=None, size_average=None, reduce=None, reduction='mean')`

<!-- implementation -->

对已经是概率的预测计算二元交叉熵。适用于二分类或每个标签独立判断的多标签任务。若模型输出原始分数，请直接使用 [BCEWithLogitsLoss](bce-with-logits.md)，以减少大分数先转成概率时的精度损失。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `weight` | jt.Var 或 None | `None` | 逐元素乘到损失上的权重，形状应能广播到预测形状。对 `(N, C)` 的预测，用 `(N, 1)` 给样本加权，用 `(C,)` 给标签加权。 |
| `size_average` | bool 或 None | `None` | 旧参数。启用归约时，`False` 表示求和，`True` 表示取均值。 |
| `reduce` | bool 或 None | `None` | 旧参数。`False` 保留全部元素，优先于 `size_average`。 |
| `reduction` | str | `'mean'` | `'none'` 保留逐元素加权损失，`'sum'` 求和，`'mean'` 将和除以元素数。仅当两个旧参数均为 `None` 时生效。 |

## 调用与返回

`criterion(output, target)` 接受形状相同的浮点张量，返回 `jt.Var`。预测概率 `p` 和目标 `t` 都应在 `[0, 1]` 内。目标可以是 0、1 或软标签，例如 `0.8`。每个位置的损失为 `-w * (t * log(p) + (1 - t) * log(1 - p))`，默认 `w = 1`。`'none'` 返回与输入同形状的张量，其他模式返回单个值。

## 权重与边界

- `'mean'` 的分母包括权重为零的位置。若要按有效权重之和求平均，先用 `'sum'`，再除以广播后的权重总和，确保分母非零。
- 指定任一旧参数时，另一个未指定的旧参数按 `True` 处理。例如只传 `reduce=True` 会选择均值，即使同时指定 `reduction='sum'`。
- 前向计算将两个对数的下限设为 `-100`。预测为 0、目标为 1 时，未加权损失为 100。反向计算对概率的导数使用 `(p - t) / max(p * (1 - p), 1e-12)`，随后计入权重和归约比例，靠近端点时仍可能很大。

## 示例

第一项权重为 2，第二项为 1，最后一项权重为 0。默认均值仍然按三项计算。另用两个端点检查对数下限。

```python
import math
import numpy as np
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
p = jt.array([0.5, 0.75, 0.25])
target = jt.array([1., 0., 1.])
w = jt.array([2., 1., 0.])
terms = nn.BCELoss(weight=w, reduction="none")(p, target)
loss = nn.BCELoss(weight=w)(p, target).sync()
assert loss.location() == "cpu"
np.testing.assert_allclose(terms.numpy(), [2 * math.log(2), math.log(4), 0], atol=1e-6)
assert abs(loss.item() - 4 * math.log(2) / 3) < 1e-6
ends = nn.BCELoss(reduction="none")(jt.array([0., 1.]), jt.array([1., 0.]))
np.testing.assert_allclose(ends.numpy(), [100., 100.], atol=1e-5)
```
