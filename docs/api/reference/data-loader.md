# jittor.dataset.DataLoader

`jittor.dataset.DataLoader(dataset: jittor.dataset.dataset.Dataset, *args, **kargs)`

<!-- implementation -->

给已有的原生 [Dataset](dataset.md) 设置批量大小、取样顺序等选项，然后直接遍历它。调用 `DataLoader(ds, batch_size=4)` 等价于 `ds.set_attrs(batch_size=4)`。如果已经在构造数据集时设置好批次选项，可以直接使用 `for batch in ds`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `dataset` | jittor.dataset.Dataset | 必填 | 已能按索引读取单条样本的数据集。对象需要提供 `set_attrs` 方法。 |
| `*args` | 位置参数 | 空元组 | 原样传给 `dataset.set_attrs`。基类只接受关键字参数，因此应留空。 |
| `**kargs` | 关键字参数 | 空字典 | 按名称更新已有属性，例如 `batch_size=4`、`shuffle=True`、`drop_last=True`、`num_workers=0`。省略的属性保留原值。 |

## 返回值与配置范围

返回原数据集实例。`loader[i]` 仍取单条样本，`len(loader)` 在基类中表示按 `total_len` 算出的批次数。单进程遍历时，加载器按索引取样、合批，再把合批结果中的 NumPy 数组转成张量。设置 `keep_numpy_array=True` 可跳过最后一步。

同一数据集上第二次调用会改变第一次返回的对象。若训练和验证要长期使用不同配置，请分别创建数据集实例。请在两次遍历之间更改选项，[set_attrs](dataset-set-attrs.md) 会重置已有工作进程。

## 常见错误

- `DataLoader(ds, 4)` 在基类上引发 `TypeError`，请写成 `DataLoader(ds, batch_size=4)`。
- 只有 `__len__` 和 `__getitem__` 的普通列表不能直接传入。要把多列等长数据按行配对，可先构造 [TensorDataset](tensor-dataset.md)。
- `sampler` 应逐个产生索引，且优先于 `shuffle`。当前原生基类不支持 `batch_sampler` 属性。

## 示例

先保留最后一条样本，再通过同一实例丢弃不足一批的样本。两次遍历都从第一条样本开始。

```python
import jittor as jt
from jittor.dataset import DataLoader, Dataset

jt.flags.use_cuda = 0

class Scores(Dataset):
    def __getitem__(self, i):
        return 10 * (i + 1)

ds = Scores().set_attrs(total_len=5)
loader = DataLoader(ds, batch_size=2, num_workers=0)
assert loader is ds and loader[2] == 30
assert len(loader) == 3
batches = list(loader)
assert batches[0].sync().location() == "cpu"
assert [b.tolist() for b in batches] == [[10, 20], [30, 40], [50]]

full = DataLoader(ds, drop_last=True)
assert full is loader and len(loader) == 2
assert [b.tolist() for b in loader] == [[10, 20], [30, 40]]
```
