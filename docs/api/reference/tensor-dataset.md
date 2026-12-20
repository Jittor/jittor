# jittor.dataset.TensorDataset

`class jittor.dataset.TensorDataset(*args)`

<!-- implementation -->

把内存中的多列数据按第 0 维配对。例如用 `TensorDataset(x, y)` 把特征和标签放在一起，各列共享同一个取样索引，打乱后仍保持对应关系。`TensorDataset` 是 `jittor.dataset.VarDataset` 的别名。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 一个或多个 jt.Var 或可索引序列 | 必填 | 每列作为单独的位置参数传入，必须支持 `len` 和整数索引，且长度相等。不同列的其余维度可以不同。 |

## 返回值与形状

返回保存原始各列引用的数据集。`ds.total_len` 为第一列的长度。`ds[i]` 按传参顺序返回列表 `[x[i], y[i]]`。若输入形状为 `(N, D)` 和 `(N,)`，则含 `B` 条样本的批次中，两个张量的形状分别为 `(B, D)` 和 `(B,)`。即使尾批只有一条样本，也会保留批次轴。

## 常见问题

- 没有输入或各列长度不同时，构造会引发 `ValueError`。`TensorDataset([x, y])` 只传入了一列，长度为 2。多个输入保存在列表 `columns` 中时用 `TensorDataset(*columns)`。
- 只有一列时仍返回列表，用 `for (x,) in ds` 解包。通过 [set_attrs](dataset-set-attrs.md) 配置批量大小和打乱顺序，构造函数只接受位置参数。
- 当前实现遍历时会强制 `num_workers=0`，也会自行合批，跳过基类的 `collate_fn`。若需自定义合批规则，可继承 [Dataset](dataset.md) 实现取样方法。

## 示例

三条样本按每批两条读取。检查第二条特征和标签的配对，以及最后一批保留的长度为 1 的轴。

```python
import jittor as jt
from jittor.dataset import TensorDataset

jt.flags.use_cuda = 0
x = jt.array([[1., 2.], [3., 4.], [5., 6.]])
y = jt.array([0, 1, 2])
ds = TensorDataset(x, y).set_attrs(batch_size=2)
assert ds.total_len == 3 and len(ds) == 2
row, label = ds[1]
assert row.tolist() == [3., 4.] and label.item() == 1
(first_x, first_y), (last_x, last_y) = list(ds)
assert first_x.sync().location() == "cpu"
assert first_x.tolist() == [[1., 2.], [3., 4.]]
assert first_y.tolist() == [0, 1]
assert list(last_x.shape) == [1, 2] and last_x.tolist() == [[5., 6.]]
assert list(last_y.shape) == [1] and last_y.tolist() == [2]
```
