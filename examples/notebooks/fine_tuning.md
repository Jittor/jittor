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

# 冻结特征层，再分组微调

假设你已有一个特征提取器，需要换一个预测任务。先只训练新加的输出层，再用较小的学习率微调已有权重。这节课不下载模型：用一个已知的单位矩阵代替预训练权重，就能逐项检查哪些参数变了、变了多少。先熟悉[模型与训练](example.md)即可，在 CPU 上运行。

## 1. 建立可复现的起点

输入有两个特征。特征层开始时原样传递两个数字，输出层要学的是用 `[2, -1]` 加权求和。四个样本分别沿两个坐标轴取正负单位向量。因为输出层初始权重为零，所有预测都为 0，平均平方误差为 (4 + 1 + 4 + 1) / 4。

```{code-cell} ipython3
import numpy as np
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0

class Predictor(nn.Module):
    def __init__(self):
        self.features = nn.Linear(2, 2, bias=False)
        self.head = nn.Linear(2, 1, bias=False)
        self.features.weight.assign(jt.array([[1., 0.], [0., 1.]]))
        self.head.weight.assign(jt.zeros((1, 2)))

    def execute(self, x):
        return self.head(self.features(x))

model = Predictor()
x = jt.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
target = jt.array([[2.], [-1.], [-2.], [1.]])

def loss():
    return ((model(x) - target) ** 2).mean()

print("initial loss:", loss().item())
assert loss().item() == 2.5
```

## 2. 找到要控制的对象

| 意图 | 操作 | 影响范围 |
|---|---|---|
| 评估模型 | `model.eval()` | 切换模块及子模块的运行模式，例如关闭 Dropout。不会自动冻结权重。 |
| 不记录一段计算的梯度 | `with jt.no_grad():` | 只影响作用域里的新计算，适合做推理。 |
| 固定某个参数 | `p.stop_grad()` | 改变该张量的求导状态。调用 train() 不会解冻它。 |

模型里只有线性层，因此这里切换模式不影响前向公式。比较预测张量与权重的求导状态，可以看到临时关闭梯度记录后，权重仍保留原先的状态。

```{code-cell} ipython3
model.eval()
assert not model.features.is_training()
assert not model.features.weight.is_stop_grad()
with jt.no_grad():
    prediction = model(x)
    assert prediction.is_stop_grad()
assert not model.head.weight.is_stop_grad()
print(prediction.tolist())
```

## 3. 只训练输出层

先冻结所有特征层参数。对整个模型调用 `train()` 会递归切换子模块，所以若已有特征层包含 BatchNorm 并且你希望保持运行统计量，应在这之后再对特征层调用 `eval()`。这里把输出层参数单独交给 SGD，避免将冻结部分纳入更新。

```{code-cell} ipython3
for p in model.features.parameters():
    p.stop_grad()
model.train()
model.features.eval()
assert model.head.is_training() and not model.features.is_training()
assert model.features.weight.is_stop_grad()
frozen = model.features.weight.numpy().copy()
head_opt = jt.optim.SGD(model.head.parameters(), lr=0.5)
for _ in range(2):
    head_opt.step(loss())
np.testing.assert_array_equal(frozen, model.features.weight.numpy())
np.testing.assert_allclose(model.head.weight.numpy(), [[1.5, -0.75]])
print("head only:", loss().item())
```

这个数据集上，每次更新把输出权重与目标之间的差距减半。两步后应得到 `[1.5, -0.75]`，损失为 0.15625。检查特征层的每个元素仍与快照完全一致，比仅仅看损失下降更能说明冻结生效。

## 4. 让特征层参与下一步反向传播

在下一次前向之前调用 [start_grad](../../docs/api/reference/var-start-grad.md)。新优化器给特征层 0.01、输出层 0.1 的学习率。第一阶段只用了无动量 SGD，所以重建优化器没有丢失动量；若在用 Adam，重建会重置一阶和二阶矩，需要单独规划状态迁移。

```{code-cell} ipython3
before = loss().item()
for p in model.features.parameters():
    p.start_grad()
model.train()
opt = jt.optim.SGD([
    {"params": model.features.parameters(), "lr": 0.01},
    {"params": model.head.parameters(), "lr": 0.1},
], lr=0.1)
opt.backward(loss())
g = model.features.weight.opt_grad(opt).numpy().copy()
assert np.linalg.norm(g) > 0
opt.step()
tuned = model.features.weight.numpy()
np.testing.assert_allclose(tuned, frozen - 0.01 * g, atol=1e-6)
after = loss().item()
print("fine-tuned:", after)
assert after < before
```

读取梯度必须在 `backward` 和 `step` 之间。检查更新后的特征权重等于原权重减去 0.01 倍梯度。这个等式只适用于这里没有动量、没有权重衰减的 SGD。更新后的损失约为 0.11852。

## 5. 评估和练习

```{code-cell} ipython3
model.eval()
with jt.no_grad():
    result = model(x).numpy()
assert result.shape == (4, 1)
print(np.round(result[:, 0], 3))
```

前两个预测应约为 1.565 和 −0.782。试着只改变特征层的学习率，记得同步修改检查更新量的等式。换成真正的预训练模型后，应该在独立验证集上选择学习率。要继续学习不同参数组的调度与恢复，见[学习率调度与恢复](schedule_resume.md)。
