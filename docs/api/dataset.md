# jittor.dataset

[返回目录](index.md) · [English](dataset.en.md)

原生 `Dataset` 同时负责读取单个样本和整理批次。实现 `__getitem__` 返回一个样本，再直接遍历数据集获取一批张量。

## 从五个样本到三次参数更新

用[快速开始](../getting-started/quickstart.md)中的直线生成五个样本。单个输入和标签的形状均为 `(1,)`。默认保留最后不足一批的样本，因此每轮有两批形状为 `(2, 1)` 的输入和最后一批形状为 `(1, 1)` 的输入。

```python
import numpy as np
import jittor as jt
from jittor.dataset import Dataset

class Line(Dataset):
    def __getitem__(self, index):
        x = np.array([index], dtype=np.float32)
        return x, 2 * x + 1

jt.flags.use_cuda = 0
data = Line().set_attrs(total_len=5, batch_size=2)
model = jt.nn.Linear(1, 1)
opt = jt.optim.SGD(model.parameters(), lr=0.01)
sizes = []
for x, y in data:
    sizes.append(x.shape[0])
    loss = ((model(x) - y) ** 2).mean()
    opt.step(loss)
jt.sync_all(True)
assert sizes == [2, 2, 1] and len(data) == 3
print(sizes)
```

`total_len` 是样本数，`len(data)` 是批次数。`set_attrs` 会修改并返回当前数据集。需要固定批量时设 `drop_last=True`，上例就只剩两批。训练时常用 `shuffle=True` 打乱顺序，验证时通常保持原顺序。先用默认的 `num_workers=0` 检查数据和标签，再按加载速度调整工作进程数。

## 数据集与加载工具

详细说明：[jittor.dataset.Dataset](reference/dataset.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/dataset
```
-->

:::{autopublicmodule} jittor.dataset
:::

## jittor.dataset.Dataset

:::{apilist} jittor.dataset.Dataset
:::
