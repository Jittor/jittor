# torch.utils.data.Subset

`class torch.utils.data.Subset(dataset, indices)`

<!-- implementation -->

用一组有序索引选取样本。适合复用已有的训练集、验证集划分，或重复读取指定样本。若要随机生成互不重叠的索引，使用 [`random_split`](torch-random-split.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `dataset` | 可索引数据集或序列 | 必填 | 原始数据源。子集保留对它的引用，读取时才访问对应样本。 |
| `indices` | 整数索引的可迭代对象 | 必填 | 按子集顺序列出原始位置，可重复。兼容层构造时执行 `list(indices)`，会一次性消耗传入的迭代器。 |

## 返回值与索引规则

返回一个 [`Dataset`](torch-dataset.md) 子类实例。`len(part)` 等于 `len(part.indices)`，包括重复项。修改传入的列表不会改变子集的索引表，修改 `part.indices` 本身会影响后续读取。原始样本没有复制，修改数据源的内容会反映到子集中。

| 读取方式 | 行为 |
|---|---|
| `part[i]` | 读取 `part.dataset[part.indices[i]]`。负的 `i` 从子集末尾计数，索引表内的负值由原数据集解释。原始位置的有效性在取样时才由数据源检查。 |
| `part[[i, j]]` 或 `part[i:j]` | 将映射后的索引列表作为一个键传给原数据集。若底层是普通 Python 列表会引发 `TypeError`。 |
| `part.__getitems__([i, j])` | [`DataLoader`](torch-data-loader.md) 自动合批时使用。优先委托给底层的 `__getitems__`，否则逐项读取并组成列表。 |

原生 [`jittor.dataset.Dataset`](dataset.md) 默认按批次计数。若用它作为数据源，先确认提供的是单条样本的索引，尤其不要用批次数代替样本总数。

## 示例：按指定顺序重复读取

子集的第一个位置和最后一个位置都指向原数据的第四条记录。

```python
from jittor.compat.shim import activate
activate()
import torch
from torch.utils.data import DataLoader, Subset

source = [10, 20, 30, 40]
indices = [3, 0, 3]
part = Subset(source, indices)
indices[0] = 2
assert len(part) == 3 and part[0] == part[-1] == 40
source[0] = 15
loader = DataLoader(part, batch_size=3, num_workers=0)
batch = next(iter(loader))
assert batch.sync().location() == "cpu"
assert batch.tolist() == [40, 15, 40]
print(batch.tolist())
```

```text
[40, 15, 40]
```
