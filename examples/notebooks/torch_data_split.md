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

# 用 Torch 接口划分并复用训练集和验证集

迁移已有训练脚本时，若验证指标发生变化，先检查两边读到的样本是否相同。本课用 11 条有编号的记录，检查划分、打乱、最后一批和标准化，再把验证数据交给原生加载器逐条核对。

本课使用 Jittor 的 Torch 兼容包和 CPU。先按[用 PyTorch API 写 Jittor](torch_compat.md)准备环境，在新进程或新内核里运行。先激活兼容层，再导入 `torch`。

## 把编号、特征和标签放在一起

给第 `i` 条记录一个特征 `10i + 5`，标签为 `i` 除以 2 的余数。这样即使打乱顺序，也能根据编号独立核对每个字段。编号只用于检查，训练时不要把它当成模型输入。

```{code-cell} ipython3
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from jittor.compat.shim import activate

activate()
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset, random_split

ids = torch.arange(11, dtype=torch.int32, device="cpu")
features = ids.float().reshape(-1, 1) * 10 + 5
targets = ids % 2
assert len(ids) == len(features) == len(targets)
records = TensorDataset(ids, features, targets)
assert ids.sync().location() == "cpu"
print(len(records), records[3][1].tolist())
```

`TensorDataset` 按第 0 维对齐所有张量。打印结果是 `11 [35.0]`，表示一共有 11 个样本，编号 3 的样本有一个值为 35 的特征。构造前显式检查长度，以免某一列少一行。

## 用独立的随机数生成器做一次划分

先决定哪八条用于训练，剩下三条用于验证。每次调用函数都新建同一种子的生成器，所以在当前环境中可以重复得到同一组索引。连续使用同一个生成器会消耗它的随机状态。

```{code-cell} ipython3
def make_split(dataset):
    gen = torch.Generator().manual_seed(71)
    return random_split(dataset, [8, 3], generator=gen)

train, val = make_split(records)
train2, val2 = make_split(records)
assert (train.indices, val.indices) == (train2.indices, val2.indices)
assert sorted(train.indices + val.indices) == list(range(len(records)))
assert set(train.indices).isdisjoint(val.indices)
print(len(train), len(val))
```

第一个检查比较两次划分的顺序，第二个检查所有编号恰好出现一次，第三个检查两组索引没有交集。随机划分不会自动保证类别平衡。同一用户有多条记录时按用户分组，预测未来时按时间划分。

## 保存具体索引，跨运行恢复

迁移框架或更换版本后，同样的种子未必产生同样的排列。把具体划分写入 JSON，再用 `Subset` 恢复，这样就可以把“划分是否一致”和“模型是否一致”分开检查。

```{code-cell} ipython3
with TemporaryDirectory() as tmp:
    path = Path(tmp) / "split.json"
    path.write_text(json.dumps({"train": train.indices, "val": val.indices}))
    saved = json.loads(path.read_text())
train = Subset(records, saved["train"])
val = Subset(records, saved["val"])
assert [int(val[i][0].item()) for i in range(len(val))] == saved["val"]
```

这里用临时文件演示读写，退出代码块后文件自动删除。用于真实训练时，把划分文件和数据版本一起保存。这里编号恰好等于行号，若原始文件可能重新排序，应保存稳定的样本标识，并在读取时重新映射到当前行号。

## 只打乱训练集，用编号逐批核对

划分决定样本属于哪个集合，`DataLoader` 的 `shuffle` 决定从集合里读取的顺序。给训练加载器另一个生成器，验证集保持保存下来的顺序。调试时保留默认的 `num_workers=0`，让断言直接在当前进程执行。

```{code-cell} ipython3
train_loader = DataLoader(train, batch_size=3, shuffle=True,
                          generator=torch.Generator().manual_seed(93))
val_loader = DataLoader(val, batch_size=2, shuffle=False)

def inspect_batches(loader):
    seen, sizes, values = [], [], []
    for row_ids, x, y in loader:
        batch_ids = row_ids.numpy()
        np.testing.assert_array_equal(x.numpy()[:, 0], batch_ids * 10 + 5)
        np.testing.assert_array_equal(y.numpy(), batch_ids % 2)
        seen.extend(batch_ids.tolist())
        sizes.append(len(batch_ids))
        values.append(x.numpy())
    return seen, sizes, np.concatenate(values)

seen, sizes, x_train = inspect_batches(train_loader)
held_out, val_sizes, x_val = inspect_batches(val_loader)
assert sorted(seen) == sorted(saved["train"])
assert held_out == saved["val"]
assert sizes == [3, 3, 2] and val_sizes == [2, 1]
print(len(records), len(train), len(train_loader), sizes, val_sizes)
```

你应看到 `11 8 3 [3, 3, 2] [2, 1]`。训练集有八个样本，每批取三个，因此 `len(train_loader)` 为 3。若只用最后一个批次的大小来推断样本总数，就会算错。这里为便于核对收集了全部特征，数据量大时应逐批累加统计量。

## 只用训练数据估计均值和标准差

先划分，再计算统计量。即使没有使用验证标签，把验证特征也纳入均值计算，仍会让验证集的信息进入训练过程。这里保留形状 `(1, 1)`，使同一组统计量可以广播到不同批量。

```{code-cell} ipython3
mean = x_train.mean(axis=0, keepdims=True)
std = x_train.std(axis=0, keepdims=True)
assert np.all(std > 0)
z_train = (x_train - mean) / std
z_val = (x_val - mean) / std
np.testing.assert_allclose(z_train.mean(axis=0), 0, atol=1e-6)
np.testing.assert_allclose(z_val * std + mean, x_val, atol=1e-5)
assert z_val.shape == (3, 1)
print("train", z_train.shape, "val", z_val.shape)
```

标准化后，训练特征的均值应接近零。验证特征无需满足这个条件。代码验证的是用训练统计量反变换后，可以还原原始验证数据。

## 在原生接口上核对同一批数据

将保存的验证编号和标准化后的特征交给原生 `TensorDataset`，保持相同的批量和顺序。先前已确认 `x_val` 按保存的编号排列，因此可逐行比较。

```{code-cell} ipython3
import jittor as jt
from jittor.dataset import TensorDataset as NativeTensorDataset

jt.flags.use_cuda = 0
ordered_ids = np.asarray(saved["val"], dtype=np.int32)
native = NativeTensorDataset(jt.array(ordered_ids), jt.array(z_val))
native.set_attrs(batch_size=2, shuffle=False)
batches = list(native)
np.testing.assert_array_equal(np.concatenate([i.numpy() for i, _ in batches]), ordered_ids)
np.testing.assert_allclose(np.concatenate([x.numpy() for _, x in batches]), z_val)
assert native.total_len == len(val) == 3
print(len(val), len(val_loader), len(native))
```

最后输出 `3 2 2`。Torch 的 `len(val)` 表示样本数，`len(val_loader)` 表示批次数。原生 `TensorDataset` 自己负责合批，`len(native)` 也表示批次数，样本数看 `native.total_len`。迁移按步更新的学习率计划时，先据此核对每轮更新次数。
