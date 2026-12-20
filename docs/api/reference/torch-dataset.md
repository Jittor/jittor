# torch.utils.data.Dataset

`class torch.utils.data.Dataset()`

<!-- implementation -->

定义按索引读取样本的数据集。子类负责把一个索引转换为一条样本，例如从记录中取出特征和标签。用 [`DataLoader`](torch-data-loader.md) 设置读取顺序和批大小，同一份数据就能交给多个加载器使用。

## 参数

基类构造函数不接受参数。在子类的 `__init__` 中保存数据或路径。`Dataset[T]` 在运行时仍是 `Dataset`，不会检查样本类型。

## 返回值与子类约定

构造返回数据集实例。基类的 `__getitem__` 会引发 `NotImplementedError`，且基类未定义 `__len__`。常用的子类方法如下。

| 方法 | 约定 |
|---|---|
| `__getitem__(self, index)` | 返回一条样本。默认采样器使用从零开始的整数索引。可返回张量、元组或字典，字段如何合批见 [`default_collate`](torch-default-collate.md)。 |
| `__len__(self)` | 返回样本数 `N`。默认采样器要用它生成索引。若无法提供长度，可向加载器传入自定义 `sampler` 或 `batch_sampler`。 |
| `__getitems__(self, indices)` | 可选。自动合批时，加载器优先调用此方法。按索引顺序返回样本列表，保留重复项，加载器随后调用 `collate_fn`。 |

两个有长度的数据集可用 `a + b` 顺序拼接成 `ConcatDataset`。仅读取部分位置时可用 [`Subset`](torch-subset.md)。只能顺序读取的流式数据可继承 `torch.utils.data.IterableDataset` 并实现 `__iter__`。

## 与原生数据集的区别

原生 [`jittor.dataset.Dataset`](dataset.md) 通过 `set_attrs` 设置批大小，基类的长度表示批次数。此处的 `Dataset` 没有该方法，`len(ds)` 应表示样本数，`len(loader)` 才表示批次数。

## 示例：从三条记录读取两批数据

每条记录含一个整数和它的平方。第二批只剩一条记录，两个字段仍各有一个批次维度。

```python
from jittor.compat.shim import activate
activate()
import torch
from torch.utils.data import Dataset, DataLoader


class Squares(Dataset):
    def __init__(self, values):
        self.values = values

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        x = self.values[index]
        return {"x": x, "square": x * x}


ds = Squares([2, 3, 4])
loader = DataLoader(ds, batch_size=2, num_workers=0)
assert len(ds) == 3 and len(loader) == 2
assert ds[1] == {"x": 3, "square": 9}
batches = list(loader)
assert all(b["square"].sync().location() == "cpu" for b in batches)
result = [(b["x"].tolist(), b["square"].tolist()) for b in batches]
assert result == [([2, 3], [4, 9]), ([4], [16])]
print(result)
```

```text
[([2, 3], [4, 9]), ([4], [16])]
```
