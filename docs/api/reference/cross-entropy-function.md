# jittor.nn.cross_entropy_loss

`jittor.nn.cross_entropy_loss(output, target, weight=None, ignore_index=None, reduction='mean')`

<!-- implementation -->

直接从浮点分数和整数类别编号计算交叉熵。适用于每个样本、词元或像素只选一个类别的任务。原生 `nn.cross_entropy` 是这个函数的别名。与 [CrossEntropyLoss](cross-entropy-loss.md) 类的默认设置有一处重要区别。函数默认检查所有编号，若数据用 `-100` 表示填充，需要显式传入 `ignore_index=-100`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `output` | jt.Var | 必填 | 未归一化的浮点分数，形状 `(N, C, ...)`。`N` 为批量大小，`C` 为类别数。 |
| `target` | jt.Var | 必填 | 形状 `(N, ...)` 的 `int32` 或 `int64` 类别编号。每个位置对应一个整数，取值在 `[0, C)` 内或等于忽略值。 |
| `weight` | jt.Var 或 None | `None` | 形状为 `(C,)` 的浮点类别权重，按目标类别选取，默认均为 1。 |
| `ignore_index` | int 或 None | `None` | 设为整数后，对应目标位置的损失和梯度为零，且该位置不计入平均分母。 |
| `reduction` | str | `'mean'` | `'none'` 保留各位置的加权损失，`'sum'` 求和，`'mean'` 除以有效位置的权重之和。 |

## 返回值与计算

返回 `jt.Var`。`'none'` 返回与 `target` 同形状的张量，其他模式返回单个值。以一行分数 `z` 和正确类别 `t` 为例，先用 `s = z - max(z)` 消去共同偏移，再计算 `log(sum(exp(s))) - s[t]` 并乘以该类别的权重。平移可防止有限大分数直接取指数时溢出。已经有对数概率时，可直接调用 [nll_loss](nll-loss.md)。

## 序列输入与填充

- 若模型输出 `(N, T, C)`，调用前用 `output.transpose(0, 2, 1)` 调整为 `(N, C, T)`，与 `(N, T)` 的目标配对。直接 `reshape` 可能混淆时间步与类别。
- `ignore_index` 仅跳过目标等于此编号的位置。若指定的编号也是合法类别，该类别在其他位置仍参与归一化。未经忽略的越界编号可能在同步时引发 `IndexError`。
- 默认均值按整批的所有有效位置加权。若所有位置均被忽略或有效权重全为零，平均会出现 `0/0`，请跳过这一批。

## 示例

一条序列包含三个词元，最后一个是填充。第一步的两个分数都为 1000，正确类别的概率为 0.5。第二步正确类别的概率为 0.75。比较逐位置结果、加权平均以及类接口的默认忽略行为。

```python
import math
import numpy as np
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
scores = jt.array([[[1000., 1000.], [0., math.log(3.)], [1., 2.]]])
logits = scores.transpose(0, 2, 1)
target = jt.array([[0, 1, -100]], dtype="int32")
weight = jt.array([1., 2.])
terms = nn.cross_entropy_loss(logits, target, weight=weight,
                              ignore_index=-100, reduction="none")
loss = nn.cross_entropy_loss(logits, target, weight=weight, ignore_index=-100).sync()
assert loss.location() == "cpu"
assert list(terms.shape) == [1, 3]
expected = [math.log(2), 2 * math.log(4 / 3), 0.]
np.testing.assert_allclose(terms.numpy(), [expected], atol=1e-6)
assert abs(loss.item() - sum(expected) / 3) < 1e-6
assert abs(nn.CrossEntropyLoss(weight=weight)(logits, target).item() - loss.item()) < 1e-6
```
