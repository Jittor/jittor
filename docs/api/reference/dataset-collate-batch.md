# jittor.dataset.Dataset.collate_batch

`jittor.dataset.Dataset.collate_batch(batch)`

<!-- implementation -->

将多条样本按字段合并成一个批次。可以直接调用 `ds.collate_batch([ds[0], ds[1]])` 检查每个字段的形状和类型。基类若设置了 `collate_fn`，此方法直接返回 `collate_fn(batch)` 的结果，跳过默认合批。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `batch` | list | 必填 | 单条样本组成的列表。默认合批要求非空，并根据第一条样本的类型决定处理方式。各样本应有相同的字段结构。 |

## 返回值与类型

设输入包含 `B` 条样本。直接调用默认方法得到以下结果。

| 样本字段 | 合批结果 |
|---|---|
| `jt.Var` 或 NumPy 数组 | 分别用 `jt.stack` 或 `np.stack` 在第 0 维堆叠。同一字段的形状要一致。 |
| PIL 图片 | 先转为数组再堆叠，保留原有轴顺序。 |
| 同类型的 Python 布尔值、整数或浮点数 | 形状为 `(B,)` 的 NumPy 数组。布尔值用 `bool`，有符号 32 位范围内的整数用 `int32`，浮点数用 `float32`。 |
| 字符串 | 保留原来的字符串序列。 |
| 字典 | 按第一项的键逐个递归合并，返回字典。 |
| 元组或列表 | 按位置递归合并，分别返回元组或列表。 |

遍历 [Dataset](dataset.md) 时还会调用 `to_jittor`，默认将 NumPy 数组转成张量，并将元组转成列表。设置 `keep_numpy_array=True` 可跳过这一步。子类可以重写合批方法，例如 [TensorDataset](tensor-dataset.md) 自行合批。

## 变长样本

不同长度的数组无法直接堆叠。不同长度的 Python 列表按 `zip` 配对，只保留最短列表覆盖的位置，后面的值会丢失。需要保留每条序列时，用 `collate_fn` 先补齐到本批的最大长度。默认方法读取空列表的首项会引发 `IndexError`，遇到不支持的字段类型会引发 `TypeError`。

## 示例

先用两个等长列表演示默认合批，再把较长的序列交给自定义函数补齐。最后单独调用 `to_jittor`，检查转换后的张量仍包含较长序列的末项。

```python
import jittor as jt
import numpy as np
from jittor.dataset import Dataset

jt.flags.use_cuda = 0
ds = Dataset()
fields = ds.collate_batch([[2, 3], [5, 6]])
assert [field.tolist() for field in fields] == [[2, 5], [3, 6]]

def pad(rows):
    width = max(map(len, rows))
    out = np.zeros((len(rows), width), dtype=np.int32)
    for i, row in enumerate(rows):
        out[i, :len(row)] = row
    return out

ds.set_attrs(collate_fn=pad)
padded = ds.collate_batch([[2, 3, 4], [5, 6]])
assert isinstance(padded, np.ndarray)
assert padded.tolist() == [[2, 3, 4], [5, 6, 0]]
tensor = ds.to_jittor(padded)
assert tensor.sync().location() == "cpu"
assert tensor.tolist() == padded.tolist()
```
