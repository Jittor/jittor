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

# 从分类分数算到混淆矩阵和 F1

一个分类器在七个样本里答对四个，却从没认出第三类。只看整体准确率，很难知道要去检查哪一类数据。这里用 Torch 接口处理一组固定的模型输出，从逐条预测算出混淆矩阵和各类别的指标，最后验证改变批量大小不会改变评估结果。

本课在 CPU 上使用 Jittor 的 Torch 兼容包和 NumPy。请在新的 Python 进程或 Notebook 内核中运行。环境准备见[用 PyTorch API 写 Jittor](torch_compat.md)。

## 固定输入，手工检查一行

每行表示一张图，每列是一个类别的原始分数。每张图只有一个正确类别，标签从 0 开始。比如第四张图的分数是 `[1, 4, 0]`，预测类别 1，而真实标签是 0。

```{code-cell} ipython3
import numpy as np
from jittor.compat.shim import activate
activate()
import torch

scores = torch.tensor([
    [4., 2., 0.], [3., 0., 1.], [5., 2., 1.], [1., 4., 0.],
    [0., 3., 1.], [3., 1., 0.], [3., 2., 1.],
], device="cpu")
truth = torch.tensor([0, 0, 0, 0, 1, 1, 2], dtype=torch.long, device="cpu")
assert scores.sync().location() == truth.sync().location() == "cpu"
assert tuple(truth.shape) == (scores.shape[0],)
classes = scores.shape[1]
print(tuple(scores.shape), tuple(truth.shape))
```

模型输出应为 `(7, 3)`，标签应为 `(7,)`。如果标签多了一个长度为 1 的轴，比较两个张量时可能会意外得到 `(7, 7)` 个结果。评估前先检查形状。

## 沿类别轴找最大值的位置

`argmax(dim=1)` 为每个样本选出分数最高的类别。只需要类别编号时，可以省略 softmax，它不会改变有限分数的大小顺序。若还要读取最大分数，用 `torch.max(scores, dim=1)` 同时取得 `values` 和 `indices`。

```{code-cell} ipython3
with torch.no_grad():
    pred = torch.argmax(scores, dim=1)
    selected = torch.max(scores, dim=1)
assert tuple(pred.shape) == tuple(truth.shape)
np.testing.assert_array_equal(pred.numpy(), [0, 0, 0, 1, 1, 0, 0])
np.testing.assert_array_equal(selected.indices.numpy(), pred.numpy())
print(pred.tolist())
```

输出是 `[0, 0, 0, 1, 1, 0, 0]`。没有一个位置是 2。下一步要分清验证集中没有第 2 类，还是模型从没选中它。

## 先累计正确数，最后除一次

按每批三个样本划分，三批大小分别是 3、3 和 1。每批计算正确数，同时按“真实类别、预测类别”的顺序给矩阵中的格子加 1。`np.add.at` 能正确处理重复索引，例如第一批连续三次写入同一个格子。

```{code-cell} ipython3
def evaluate(logits, labels, batch_size):
    size = logits.shape[1]
    counts = np.zeros((size, size), dtype=np.int64)
    per_batch = []
    correct = total = 0
    with torch.no_grad():
        for start in range(0, len(labels), batch_size):
            target = labels[start:start + batch_size]
            guess = logits[start:start + batch_size].argmax(dim=1)
            hits = int((guess == target).sum().item())
            correct += hits
            total += len(target)
            per_batch.append(hits / len(target))
            np.add.at(counts, (target.numpy(), guess.numpy()), 1)
    return counts, correct / total, per_batch

matrix, accuracy, parts = evaluate(scores, truth, 3)
np.testing.assert_allclose(parts, [1., 1 / 3, 0.])
np.testing.assert_allclose(accuracy, 4 / 7)
print("sample mean", round(accuracy, 4), "batch mean", round(float(np.mean(parts)), 4))
```

逐批准确率是 1、1/3 和 0，直接平均得到约 0.444。这样最后那一张图就占了三分之一的权重。按图片数计算的准确率是 `4 / 7 ≈ 0.571`。这里把少量数据读回 CPU 便于逐项核对，评估大数据集时可先在设备上累加计数，减少频繁同步。

## 先看行，再看列

```{code-cell} ipython3
np.testing.assert_array_equal(matrix, [[3, 1, 0], [1, 1, 0], [1, 0, 0]])
assert matrix.shape == (classes, classes)
assert matrix.sum() == len(truth)
assert matrix.trace() / matrix.sum() == accuracy
print(matrix)
```

| 真实类别 | 预测 0 | 预测 1 | 预测 2 |
|---|---|---|---|
| 0 | 3 | 1 | 0 |
| 1 | 1 | 1 | 0 |
| 2 | 1 | 0 | 0 |

矩阵第三行表明验证集中确实有一个类别 2 的样本，模型把它认成了类别 0。第三列全为零，说明模型从未预测类别 2。排查时可以先显示这个样本，核对标签映射和预处理，再检查该类在训练集中的数量。

## 计算每个类别的精确率和召回率

对角线上的真阳性数记为 TP。一个类别的精确率为 TP 除以该列总数，表示预测为这一类的样本中有多少正确。召回率为 TP 除以该行总数，表示真实属于该类的样本中有多少被找到。F1 可直接写成 `2 × TP / (行总数 + 列总数)`。

某一类从未被预测时，精确率分母为零。本例明确约定分母为零时返回 0，并保留该类参与平均。报告结果时应同时说明这个约定。

```{code-cell} ipython3
def divide_or_zero(numerator, denominator):
    out = np.zeros_like(numerator, dtype=np.float64)
    return np.divide(numerator, denominator, out=out, where=denominator != 0)

tp = matrix.diagonal()
support = matrix.sum(axis=1)
predicted = matrix.sum(axis=0)
precision = divide_or_zero(tp, predicted)
recall = divide_or_zero(tp, support)
f1 = divide_or_zero(2 * tp, predicted + support)
np.testing.assert_allclose(precision, [0.6, 0.5, 0])
np.testing.assert_allclose(recall, [0.75, 0.5, 0])
np.testing.assert_allclose(f1, [2 / 3, 0.5, 0])
print(np.column_stack([support, predicted, precision, recall, f1]).round(3))
```

打印的五列依次是真实数量、预测数量、精确率、召回率和 F1。第一类被预测了五次，其中三次正确，所以精确率为 0.6。实际属于这一类的有四张，因此召回率为 0.75。

## 宏平均和按样本数加权的平均各回答什么？

宏平均让三个类别的 F1 同等重要。加权平均按各类别的真实样本数分配权重，样本较多的类别影响更大。最后换四种批量大小重新评估，检查整张混淆矩阵。

```{code-cell} ipython3
macro = float(f1.mean())
weighted = float(np.average(f1, weights=support))
np.testing.assert_allclose([macro, weighted], [7 / 18, 11 / 21])
for size in (1, 2, 4, 7):
    other, acc, _ = evaluate(scores, truth, size)
    np.testing.assert_array_equal(other, matrix)
    assert acc == accuracy
print(f"accuracy={accuracy:.3f} macro-F1={macro:.3f} weighted-F1={weighted:.3f}")
```

预期准确率为 0.571，宏平均 F1 为 0.389，加权 F1 为 0.524。若任务特别关心稀少类别，建议同时查看逐类召回率和样本数。这里类别 2 只有一张图，还需要更多验证样本才能判断这个问题是否普遍。训练和验证数据如何分开，参见[划分与复用数据集](torch_data_split.md)。
