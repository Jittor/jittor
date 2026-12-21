# jittor.nn.nll_loss

`jittor.nn.nll_loss(output, target, weight=None, ignore_index=-100, reduction='mean')`

<!-- implementation -->

从每个位置的类别对数概率中取出正确类别的值，取负号后得到负对数似然损失。适合已有 `nn.log_softmax` 输出的分类模型。若手头是原始分数，请使用 [cross_entropy_loss](cross-entropy-function.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `output` | jt.Var | 必填 | 浮点自然对数概率。单个样本形状为 `(C,)`，带批次时形状为 `(N, C, ...)`，类别轴为第 1 轴。 |
| `target` | jt.Var | 必填 | `int32` 或 `int64` 类别编号。去掉 `output` 的类别轴后即为目标形状。除忽略值外，编号应在 `[0, C)` 内。 |
| `weight` | jt.Var 或 None | `None` | 形状 `(C,)` 的浮点类别权重。每个位置按目标编号选取一个权重，默认均为 1。 |
| `ignore_index` | int | `-100` | 忽略目标编号等于此值的位置。可使用类别范围外的填充编号。 |
| `reduction` | str | `'mean'` | `'none'` 保留逐位置损失，`'sum'` 求和，`'mean'` 用总损失除以有效目标的权重之和。 |

## 返回值与形状

返回 `jt.Var`。求和或取平均得到单个值。`'none'` 返回形状与目标一致的损失，忽略位置为零。

| 任务 | `output` | `target` 和 `'none'` 的结果 |
|---|---|---|
| 单条样本 | `(C,)` | 标量 `()` |
| 批量分类 | `(N, C)` | `(N,)` |
| 分割 | `(N, C, H, W)` | `(N, H, W)` |

对有效目标 `t`，损失为 `-weight[t] * output[t]`，其中只写出了类别轴的索引。重复出现的类别按出现次数重复计入分母。若全部位置都被忽略或有效权重均为零，平均会出现 `0/0`，应跳过这样的批次。

## 输入检查

调用前检查每条样本都有且仅有一个对应目标，类别权重是一维向量，非忽略标签都在类别范围内。当前版本的部分执行路径会把越界编号当成零损失，或在权重形状不匹配时发生广播。不要依赖运行时报错来发现这些输入问题。

函数直接读取指定类别的值，不会重新归一化。传入正概率会得到负损失。若某类别的概率为零，其对数为负无穷，选中该类别时损失可能为正无穷。由原始分数计算对数概率时，优先使用 `nn.log_softmax(logits, dim=1)` 避免先求概率再取对数时出现下溢。

## 示例

三个样本的目标依次为类别 0、类别 1 和填充编号。前两项对应的概率为 0.5 和 0.25，权重为 2 和 3，因此平均时分母是 5。

```python
import math
import numpy as np
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
logp = jt.array([[0.5, 0.5], [0.75, 0.25], [0.5, 0.5]]).log()
target = jt.array([0, 1, -100], dtype="int32")
weight = jt.array([2., 3.])
rows = nn.nll_loss(logp, target, weight=weight, reduction="none")
loss = nn.nll_loss(logp, target, weight=weight).sync()
assert loss.location() == "cpu"
expected = [2 * math.log(2), 3 * math.log(4), 0.]
np.testing.assert_allclose(rows.numpy(), expected, atol=1e-6)
assert abs(loss.item() - sum(expected) / 5) < 1e-6
```
