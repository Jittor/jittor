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

# 第一次训练：从坐标预测类别

给定一个点的横纵坐标，判断它属于哪一簇。你将自己生成数据、训练分类器、在新数据上评估，并把权重加载到另一个模型里做预测。整篇只需要 CPU，不下载数据。

先按[安装指南](../../docs/getting-started/installation.md)安装 Jittor 2.0。在一个新 Python 进程或空白 Notebook 中，从上到下运行。随机种子让你修改学习率时能从同样的初始权重出发。

```{code-cell} ipython3
import tempfile
from pathlib import Path

import numpy as np
import jittor as jt
from jittor import nn
from jittor.dataset import Dataset

jt.flags.use_cuda = 0
jt.set_global_seed(42)
print(jt.__version__)
```

## 1. 把单个样本组成批次

生成两簇点，中心分别是 `(-1, -1)` 和 `(1, 1)`。每个点的坐标叠加随机噪声，两类标签用整数 0 和 1 表示。训练集和验证集使用不同种子，避免在训练时看过的点上检验效果。

`__getitem__` 每次取出**一个点和一个标签**。遍历原生 `Dataset` 时它会自动把多个样本堆起来。训练时打乱顺序，验证时保留顺序，方便定位具体样本。

```{code-cell} ipython3
class Points(Dataset):
    def __init__(self, count, seed, shuffle=False):
        super().__init__()
        self.set_attrs(total_len=count, batch_size=16, shuffle=shuffle)
        rng = np.random.default_rng(seed)
        self.labels = np.arange(count, dtype=np.int32) % 2
        centers = np.array([[-1, -1], [1, 1]], dtype=np.float32)
        noise = rng.normal(0, 0.3, (count, 2)).astype(np.float32)
        self.points = centers[self.labels] + noise

    def __getitem__(self, index):
        return self.points[index], self.labels[index]


train = Points(128, seed=1, shuffle=True)
valid = Points(64, seed=2)
x, target = next(iter(valid))
print(list(x.shape), list(target.shape), len(train))
assert list(x.shape) == [16, 2] and list(target.shape) == [16]
```

输出的 `[16, 2]` 是 16 个点，每个点有两个坐标；`[16]` 是它们的类别。128 个训练样本按每批 16 个分成 8 批，`len(train)` 因此是 8。

## 2. 让网络输出每个类别的分数

第一层把两个坐标变为八个特征。ReLU 将负值截为零，第二层为每个点输出两个分数。这里两个维度恰好相等：输入的 2 代表坐标数量，输出的 2 代表类别数量。增加一个类别只需改变输出宽度和相应的数据生成规则。

把层放在构造函数里会让每次前向使用同一组参数。原生模块在 `execute` 里定义计算，调用时使用 `model(x)`。

```{code-cell} ipython3
class Classifier(nn.Module):
    def __init__(self):
        self.hidden = nn.Linear(2, 8)
        self.output = nn.Linear(8, 2)

    def execute(self, x):
        return self.output(nn.relu(self.hidden(x)))


model = Classifier()
scores = model(x)
assert list(scores.shape) == [16, 2]
print(scores[:2].numpy())
```

## 3. 在没参与训练的点上评价

先测随机初始化模型的成绩。对每行取分数最大的类别。原生 `jt.argmax` 同时返回下标和最大值，这里要的是下标。若沿第 0 维求最大值，就变成了为每个类别选一个样本。

`eval()` 切换模块的运行模式；`no_grad()` 避免为验证建立反向图。统计所有正确样本数再除以总样本数，这样最后一个批次较小时也不会获得额外权重。

```{code-cell} ipython3
def accuracy(model, dataset):
    model.eval()
    correct = 0
    count = 0
    with jt.no_grad():
        for inputs, labels in dataset:
            indices, values = jt.argmax(model(inputs), dim=1)
            correct += (indices == labels).sum().item()
            count += inputs.shape[0]
    return correct / count


print("Before training:", accuracy(model, valid))
```

## 4. 调整参数

交叉熵比较原始分数和正确类别，内部处理归一化，无需提前调用 softmax。原生 `optimizer.step(loss)` 同时计算梯度和更新权重。每轮开始时用 `train()` 从验证模式切回训练模式。

本例只有 40 次参数更新。为了看清变化，每批读一次损失；大型模型可减少读数频率，避免频繁等待设备。

```{code-cell} ipython3
optimizer = jt.optim.SGD(model.parameters(), lr=0.1)
for epoch in range(5):
    model.train()
    total_loss = 0.0
    for inputs, labels in train:
        loss = nn.cross_entropy_loss(model(inputs), labels)
        optimizer.step(loss)
        total_loss += loss.item()
    score = accuracy(model, valid)
    print(epoch + 1, round(total_loss / len(train), 4), score)

assert score >= 0.95
```

目标是至少正确分类 95% 的验证样本。这两个簇相隔很远，任务容易；即使随机初始化时准确率已经很高，也要观察损失有没有继续下降。

## 5. 保存后重新预测

用新的模型实例读回权重，比较两个模型给同一批新点打出的全部分数。只比较预测类别容易漏掉分数上的变化。临时目录会自动删除；实际项目可改用固定路径。这一步只保存权重，继续训练还应保存[优化器和训练进度](checkpointing.md)。

```{code-cell} ipython3
probe = jt.array([[-1.0, -0.8], [0.8, 1.0]])
with tempfile.TemporaryDirectory() as folder:
    path = str(Path(folder) / "points.pkl")
    model.save(path)
    restored = Classifier()
    restored.load(path)
    restored.eval()
    with jt.no_grad():
        expected = model(probe).numpy()
        actual = restored(probe).numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    predictions = actual.argmax(axis=1).tolist()
    print(predictions)
    assert predictions == [0, 1]
```

## 6. 自己试一试

- 把噪声标准差从 0.3 改成 1.0，从第一段重新运行。两簇重叠后，为什么提高模型容量也未必能达到 95%？将原先针对低噪声的准确率断言改成记录结果。
- 只把训练集和验证集的批量改成 8。第一批的形状、每轮的更新次数和前面的断言会怎样变化？
- 想用真实图片替代坐标，先看[数据加载与变换](data_pipeline.md)，再训练一个[残差网络](resnet_training.md)。
