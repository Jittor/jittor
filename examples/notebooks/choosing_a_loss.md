---
jupytext:
  formats: md:myst,ipynb
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.17.3
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 分类、标签与回归任务怎么选损失函数

一张图里有一只红色的小鸟。模型输出三个分数。若任务是判断它属于哪一种鸟，分数之间需要竞争。若任务是标注“有鸟”“有车”“红色”，第一项和第三项可以同时成立。即使输出张量完全一样，标签格式、损失函数和预测方法也会不同。

本课在 CPU 上运行。先用手算和 NumPy 验证每个损失值，再比较大误差、小误差得到的梯度。如果还不熟悉训练循环，可以先完成[第一次训练](getting_started.md)。

| 模型要回答的问题 | 模型输出 | 标签 | 可从哪个接口开始 |
|---|---|---|---|
| 每张图属于哪一类？ | `(N, C)` 原始分数 | `(N,)` 整数类别编号 | `nn.CrossEntropyLoss` |
| 哪些标签成立？ | `(N, C)` 原始分数 | `(N, C)` 浮点值 | `nn.BCEWithLogitsLoss` |
| 这个数值是多少？ | `(N, 1)` | `(N, 1)` 浮点值 | `nn.MSELoss` 或 `nn.L1Loss` |

## 把两类标注放在一起看

`N` 是批量大小，`C` 是类别数。原始分数也叫 logits，可以是任意有限实数。下面两张图的单选标签分别是类别 0 和类别 1。多选标注中，第一张图同时满足标签 0 和 2。

```{code-cell} ipython3
import math
import numpy as np
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
scores = jt.array([[2.0, -1.0, 2.0], [-1.0, 2.0, -1.0]])
classes = jt.array([0, 1], dtype="int32")
tags = jt.array([[1., 0., 1.], [0., 1., 0.]])
assert tuple(classes.shape) == (2,)
assert tuple(tags.shape) == tuple(scores.shape) == (2, 3)
print(scores.numpy(), classes.numpy(), tags.numpy(), sep="\n")
```

## 单选分类中只有相对分数起作用

交叉熵接收原始分数，内部计算正确类别的负对数概率。先用 `reduction="none"` 查看每张图的损失。第一行分数为 `[2, -1, 2]`。三项同时减去 2 再取指数，就能算出正确类别的概率 `1 / (2 + exp(-3))`。

```{code-cell} ipython3
ce = nn.CrossEntropyLoss(reduction="none")
per_image = ce(scores, classes)
expected = np.log([2 + math.exp(-3), 1 + 2 * math.exp(-3)])
np.testing.assert_allclose(per_image.numpy(), expected, atol=1e-6)
np.testing.assert_allclose(ce(scores + 10, classes).numpy(), expected, atol=1e-6)
print(per_image.numpy().round(4))
```

期望输出约为 `[0.7177, 0.0949]`。第一张图有两个并列最高分，模型仍有很大不确定性。给每个分数都加 10 不会改变相对大小或损失。训练时可以直接把线性层的输出传入交叉熵，推理时按类别轴选最高分。

## 多标签任务中每个分数独立判断

二元交叉熵的每个位置都有一个目标。`BCEWithLogitsLoss` 在内部处理 sigmoid，直接传入分数。若用 0.5 作为概率阈值，等价于检查原始分数是否大于等于 0。下面用 NumPy 的 `logaddexp` 独立计算每项损失，避免直接对较大的分数求指数。

```{code-cell} ipython3
bce = nn.BCEWithLogitsLoss(reduction="none")
per_tag = bce(scores, tags)
z = scores.numpy()
y = tags.numpy()
expected_tags = np.logaddexp(0, z) - y * z
np.testing.assert_allclose(per_tag.numpy(), expected_tags, atol=1e-6)
np.testing.assert_array_equal(z >= 0, y == 1)
assert bce(scores + 10, tags).mean().item() > per_tag.mean().item()
print(per_tag.numpy().round(4))
```

这次的损失保留了 `(2, 3)` 形状。所有分数都加 10 后，原本为负的分数也变成了正数，导致负标签的损失变大。只有一个二分类问题时，分数和目标都可以是 `(N, 1)`。若数据已经是概率，使用 `nn.BCELoss`。

## 加权以后，平均值除以什么？

给三个类别设置权重 1、3 和 2。单选任务中，两张图实际命中的权重是 1 和 3，分母为 4。多标签任务里 `pos_weight` 只放大正项，默认均值仍除以所有六个位置。

```{code-cell} ipython3
weights = jt.array([1., 3., 2.])
weighted_ce = nn.CrossEntropyLoss(weight=weights)(scores, classes)
weighted_bce = nn.BCEWithLogitsLoss(pos_weight=weights)(scores, tags)
ce_reference = (expected[0] + 3 * expected[1]) / 4
bce_reference = (expected_tags * np.where(y == 1, [1, 3, 2], 1)).mean()
np.testing.assert_allclose(weighted_ce.item(), ce_reference, atol=1e-6)
np.testing.assert_allclose(weighted_bce.item(), bce_reference, atol=1e-6)
print(round(weighted_ce.item(), 4), round(weighted_bce.item(), 4))
```

两个结果分别约为 0.2506 和 0.2836。两者在解决不同的问题，数值大小不能用来判断哪种损失更好。检查模型时建议先查看每项损失和标签，再确认使用的是哪一种分母。

## 回归任务先检查形状，再看异常值

每条样本预测一个数。`(2, 1)` 的预测和 `(2,)` 的目标相减会广播出四个差值。先把目标转为列向量，确保每个预测只与对应目标比较。两条样本的误差分别是 0.5 和 5。

```{code-cell} ipython3
pred = jt.array([[1.5], [8.0]])
actual = jt.array([1., 3.])
assert tuple((pred - actual).shape) == (2, 2)
actual = actual.reshape((-1, 1))
assert tuple(pred.shape) == tuple(actual.shape)
mse = nn.MSELoss(reduction="none")(pred, actual)
mae = nn.L1Loss(reduction="none")(pred, actual)
smooth = nn.smooth_l1_loss(actual, pred, beta=1.0, reduction="none")
errors = np.column_stack([v.numpy().ravel() for v in (mse, mae, smooth)])
np.testing.assert_allclose(errors, [[0.25, 0.5, 0.125], [25, 5, 4.5]])
print(errors)
```

输出的三列分别是平方误差、绝对误差和平滑 L1。令绝对误差为 `d`。当 `beta=1` 时，平滑 L1 在 `d < 1` 时为 `d² / 2`，在更大误差处为 `d - 0.5`。观察第二行，平方误差已增至 25。

## 比较一次反向传播

对每列取均值，求它对两个预测值的梯度。这里两个预测都比目标大，所以梯度均为正。梯度下降会把预测往下调。

```{code-cell} ipython3
def gradient(loss):
    return jt.grad(loss.mean(), pred).numpy().ravel()

grads = np.column_stack([gradient(v) for v in (mse, mae, smooth)])
np.testing.assert_allclose(grads, [[0.5, 0.5, 0.25], [5., 0.5, 0.5]])
print(grads)
```

平方误差的梯度分别是 0.5 和 5，大误差得到更强的修正。绝对误差给出的两个梯度都是 0.5。平滑 L1 让大误差的梯度保持在 0.5，小误差的梯度降至 0.25。如果需要排除补齐的时间步，请继续阅读[变长序列合批](variable_length_batches.md)。
