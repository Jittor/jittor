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

# 把变长序列放进同一批，训练时忽略补位

一台传感器记录了三次读数，另一台只记录了一次。把它们放进同一个矩阵，需要补齐两个位置。读数本身可以是 0，怎么区分真正的零和后来补进去的零？

这一课用原生 `Dataset` 自定义合批，训练一个逐点校准模型，再从梯度和整轮误差两个角度检查补位是否影响结果。可以先读[数据加载与预处理](data_pipeline.md)。所有步骤都在 CPU 上运行。

## 让单个样本保留原长

每一行代表一台传感器。`__getitem__` 只负责取回一条一维数组。这里选择拒绝空序列，避免出现一批数据没有有效读数、平均误差的分母为零的情况。如果空序列在业务里有意义，需要单独定义其处理方式。

```{code-cell} ipython3
import numpy as np
import jittor as jt
from jittor.dataset import Dataset

jt.flags.use_cuda = 0
rows = [[0, 1, 2], [-1], [1, 2], [2, 0, 1, -1], [2]]

class Readings(Dataset):
    def __init__(self, rows):
        super().__init__()
        if not rows or any(len(row) == 0 for row in rows):
            raise ValueError("Expected nonempty sequences")
        self.rows = rows
        self.set_attrs(total_len=len(rows))

    def __getitem__(self, index):
        return np.asarray(self.rows[index], dtype=np.float32)

data = Readings(rows).set_attrs(batch_size=2, shuffle=False)
print(data[0], data[1])
```

第一条形状是 `(3,)`，第二条是 `(1,)`，不能直接堆叠。样本应该补到多长，要等选定同批的其他样本后才能决定。

## 用长度构造掩码

`collate_fn` 收到本批的样本列表。在本批最长序列的末尾对齐右边界，短序列右侧补零。对第 `i` 行、第 `j` 列，如果 `j < lengths[i]`，这个位置就有效。合批函数返回两个同形状的 NumPy 数组，迭代器会把它们转成张量。

```{code-cell} ipython3
def pad_batch(batch):
    lengths = np.array([len(row) for row in batch], dtype=np.int32)
    width = int(lengths.max())
    values = np.zeros((len(batch), width), dtype=np.float32)
    for i, row in enumerate(batch):
        values[i, :len(row)] = row
    valid = np.arange(width)[None, :] < lengths[:, None]
    return values, valid.astype(np.float32)

data.set_attrs(collate_fn=pad_batch)
x, mask = next(iter(data))
np.testing.assert_array_equal(x.numpy(), [[0, 1, 2], [-1, 0, 0]])
np.testing.assert_array_equal(mask.numpy(), [[1, 1, 1], [1, 0, 0]])
print(x.numpy(), mask.numpy(), sep="\n")
```

第一行第一个位置和第二行最后两个位置的值都是 0，掩码却分别为 1、0、0。用 `x != 0` 生成掩码会错误丢掉第一条读数。掩码使用 FP32，方便稍后与逐点误差相乘。

## 手算一次损失，再检查反向传播

令校准目标为 `2x + 1`。先假设模型在所有位置都预测 0。四个真实目标是 1、3、5 和 −1，所以均方误差是 `(1 + 9 + 25 + 1) / 4 = 9`。先把补位误差乘成零，再除以有效位置数。如果乘完掩码后直接调用 `mean()`，分母仍然是 6，错误地得到 6。

```{code-cell} ipython3
def masked_mse(prediction, target, mask):
    return (((prediction - target) ** 2) * mask).sum() / mask.sum()

target = 2 * x + 1
probe = jt.zeros_like(target).start_grad()
loss = masked_mse(probe, target, mask)
grad = jt.grad(loss, probe)
np.testing.assert_allclose(loss.item(), 9.0)
np.testing.assert_allclose(grad.numpy(), [[-0.5, -1.5, -2.5], [0.5, 0, 0]])
print(loss.item(), grad.numpy())
```

单个预测的梯度是 `2 × (预测值 − 目标值) × 掩码 / 有效位置数`。真正的零读数对应梯度 −0.5，补位的两个梯度都为零。这样即使补位处的目标算出来也是 1，它们也不会推动参数更新。

## 训练可学习的斜率和偏置

用两个标量拟合校准关系。每批用该批有效读数的平均误差更新一次。两项参数从零开始，训练后应分别接近 2 和 1。

```{code-cell} ipython3
weight = jt.array([0.0]).start_grad()
bias = jt.array([0.0]).start_grad()
opt = jt.optim.SGD([weight, bias], lr=0.1)
for epoch in range(12):
    for x, mask in data:
        output = weight * x + bias
        opt.step(masked_mse(output, 2 * x + 1, mask))
print(round(weight.item(), 3), round(bias.item(), 3))
```

这里的模型独立处理每个位置。如果换成自注意力模型，还需要在计算注意力时遮住补位，否则有效位置的表示也会受到补位影响。参见[从零实现 Transformer](transformer.md)。

## 用未补齐的原始数据核对整轮误差

训练结束后固定参数，重新遍历一轮。三批分别有 4、6、1 个有效位置。如果简单平均三批的误差，最后一个读数就会占总权重的三分之一。这里让每条读数权重相同，因此累加平方误差和有效读数的总数。

```{code-cell} ipython3
squared_error = 0.0
count = 0
shapes = []
with jt.no_grad():
    for x, mask in data:
        shapes.append(tuple(x.shape))
        error = weight * x + bias - (2 * x + 1)
        squared_error += ((error ** 2) * mask).sum().item()
        count += int(mask.sum().item())
mse = squared_error / count
flat = np.concatenate(rows).astype(np.float64)
reference = np.mean((weight.item() * flat + bias.item() - (2 * flat + 1)) ** 2)
assert count == 11 and shapes == [(2, 3), (2, 4), (1, 1)]
np.testing.assert_allclose(mse, reference, atol=1e-7)
assert mse < 0.001
print(shapes, count, mse)
```

你应该看到三种批次形状和 11 条有效读数。最后用 NumPy 将所有原始序列直接拼接，独立计算相同的误差。这个对照还检查了最后一个不足整批的样本是否被遗漏。

**练习**　保持训练好的参数不变，只在最后一次评估前把批量改成 3，并相应修改形状断言。新形状应为 `(3, 3)` 和 `(2, 4)`，读数总数和整轮误差在浮点容差内保持不变。
