# jittor.dataset.Dataset.set_attrs

`jittor.dataset.Dataset.set_attrs(**kw)`

<!-- implementation -->

在原数据集上修改一个或多个已有属性。自定义 [Dataset](dataset.md) 常用它在初始化时声明样本数，训练和评估时也可用它调整批量大小或控制是否保留尾批。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `**kw` | 关键字参数 | 空字典 | 属性名与新值，例如 `total_len=100`、`batch_size=8`、`shuffle=True`、`drop_last=False`。未传入的配置保持原值。 |

## 返回值与副作用

返回 `self`，可以链式调用。各属性按传入顺序赋值，之后调用 `reset()` 释放已有工作进程，下次遍历时按需重建。即使没有传入任何关键字也会调用 `reset()`。请先结束当前遍历再更改配置。如果要调整已有进程池的 `num_workers`，先调用 `ds.reset()`，让旧进程池按原来的进程数停止。

## 使用边界

- `total_len` 是非负样本数，`batch_size` 是正整数。修改 `total_len` 只会改变索引范围，不会增删底层数据。基类 `len(ds)` 按这两个值和 `drop_last` 计算批次数。
- 每次赋值前用 `assert hasattr(self, key)` 检查名称。通常拼错名称会引发 `AssertionError`，此前已完成的赋值仍然生效。子类自定义字段请先在构造函数中定义。
- 这里只做属性赋值。若用 `set_attrs(seed=7)` 更换种子，再调用 [set_epoch](dataset-set-epoch.md) 才能用新种子重建打乱顺序所用的生成器。

## 示例

先按每批两条保留尾批，再把批量改为三并丢弃尾批。最后一条样本仍可用索引访问。

```python
import jittor as jt
from jittor.dataset import Dataset

jt.flags.use_cuda = 0

class Squares(Dataset):
    def __getitem__(self, i):
        return i * i

ds = Squares()
assert ds.set_attrs(total_len=5, batch_size=2) is ds
assert len(ds) == 3
assert [b.tolist() for b in ds] == [[0, 1], [4, 9], [16]]
ds.set_attrs(batch_size=3, drop_last=True)
assert len(ds) == 1 and ds[4] == 16
batch = next(iter(ds))
assert batch.sync().location() == "cpu"
assert batch.tolist() == [0, 1, 4]
```
