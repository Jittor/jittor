# torch.utils.data.TensorDataset

`class torch.utils.data.TensorDataset(*tensors)`

<!-- implementation -->

把多个张量沿第 0 维配对为一个可索引的 [`Dataset`](torch-dataset.md)。例如特征矩阵和标签向量共享样本编号，即使打乱读取顺序，特征与标签仍然一一对应。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*tensors` | 任意个 Tensor 位置参数 | 无 | 每个张量至少一维，首维长度应相同，其余维度和数据类型可以不同。传 `TensorDataset(x, y)`，已有序列时用 `TensorDataset(*fields)` 展开。 |

## 返回值与形状

返回的数据集在 `ds.tensors` 中保存原张量的元组，构造时不复制数据。`len(ds)` 取第一个张量的长度。当前兼容层没有在构造时核对其他张量的首维。较短的字段可能在读取时越界，较长字段的多余行不会被默认采样器访问。无参数时长度为零。

- 单个整数索引 `ds[i]` 返回 `tuple(t[i] for t in ds.tensors)`。即使只有一个字段，也要用 `(x_i,) = ds[i]` 解包。
- 若 `x` 为 `(N, D)`，`y` 为 `(N,)`，则单条样本包含长度为 `D` 的向量和标量标签。用 [`DataLoader`](torch-data-loader.md) 默认合批后，得到包含两个张量的列表，形状分别为 `(B, D)` 和 `(B,)`，其中 `B` 是本批实际样本数。
- 对于普通 `TensorDataset` 和默认合批函数，兼容层可一次按整批索引取行，保留顺序和重复项。自定义 `collate_fn` 可接收原始样本元组组成的列表。

原生 [`jittor.dataset.TensorDataset`](tensor-dataset.md) 要求至少传一列，构造时检查各列等长，单条样本用列表表示，批大小由数据集管理。兼容层的单条样本用元组表示，批大小在加载器上配置。

## 示例：同步选取特征和标签

让采样器先取第三行，再取第一行，核对两个字段的顺序。

```python
from jittor.compat.shim import activate
activate()
import torch
from torch.utils.data import DataLoader, TensorDataset

x = torch.tensor([[2., 3.], [4., 5.], [6., 7.]], device="cpu")
y = torch.tensor([20, 40, 60], device="cpu")
ds = TensorDataset(x, y)
assert len(ds) == 3 and ds[1][0].tolist() == [4., 5.]
loader = DataLoader(ds, batch_sampler=[[2, 0]], num_workers=0)
features, labels = next(iter(loader))
assert features.sync().location() == labels.sync().location() == "cpu"
assert tuple(features.shape) == (2, 2) and tuple(labels.shape) == (2,)
assert features.tolist() == [[6., 7.], [2., 3.]]
assert labels.tolist() == [60, 20]
print(features.tolist(), labels.tolist())
```

```text
[[6.0, 7.0], [2.0, 3.0]] [60, 20]
```
