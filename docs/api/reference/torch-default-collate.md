# torch.utils.data.default_collate

`torch.utils.data.default_collate(batch)`

<!-- implementation -->

把一组样本按字段合成一批数据。通常在 [`DataLoader`](torch-data-loader.md) 开启自动合批且未指定 `collate_fn` 时使用。也可以在自己的合批函数中先补齐变长字段，再调用它。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `batch` | 非空样本序列 | 必填 | 通常为长度 `B` 的列表。按首条样本选择合批规则，嵌套字段也按各自的第一个值处理。保持样本结构、对应字段的类型和形状一致。空列表会引发 `IndexError`。 |

## 返回值、形状与类型

| 单条样本或字段 | 默认结果 |
|---|---|
| 形状为 `S` 的张量 | 沿新第 0 维堆叠成形状 `(B, *S)` 的张量。所有输入均无需梯度时，输出也无需梯度。 |
| NumPy 数值数组或标量 | 先用 `numpy.stack` 合并，再按合并后的 NumPy 类型转换为对应张量，不要求梯度。 |
| Python `bool`、`int`、`float` | 形状为 `(B,)` 的张量，类型依次为 `torch.bool`、`torch.int64`、`torch.float64`。 |
| 字典 | 按第一条记录的键递归合批，返回字典。后续记录缺键会引发 `KeyError`，多出的键会被忽略。 |
| 列表或普通元组 | 各位置分别递归合批，返回字段列表。长度不一致会引发 `RuntimeError`。具名元组保留原类型。 |
| 字符串、字节串及未匹配的对象 | 原样返回这一组值。自定义对象可能仍是列表，必要时应自定义 `collate_fn`。 |

原生 [`jittor.dataset.Dataset`](dataset.md) 默认将常见的小整数和 Python 浮点数分别合成 `int32` 和 `float32`。这里的整数与浮点数默认使用 64 位。需要 `float32` 特征时，先将每条特征转为对应类型的张量。

## 示例：区分向量和字段列表

相同的数值用张量表示时得到两行特征，用 Python 列表表示时得到两个独立字段。字符串标签仍按样本顺序排列。

```python
from jittor.compat.shim import activate
activate()
import torch
from torch.utils.data import default_collate

samples = [
    {"x": torch.tensor([1., 2.], device="cpu"), "ids": [1, 2], "name": "a"},
    {"x": torch.tensor([3., 4.], device="cpu"), "ids": [3, 4], "name": "b"},
]
batch = default_collate(samples)
assert batch["x"].sync().location() == "cpu"
assert batch["x"].tolist() == [[1., 2.], [3., 4.]]
assert all(field.dtype == torch.int64 for field in batch["ids"])
columns = [field.tolist() for field in batch["ids"]]
assert columns == [[1, 3], [2, 4]]
assert batch["name"] == ["a", "b"]
print(batch["x"].tolist(), columns)
```

```text
[[1.0, 2.0], [3.0, 4.0]] [[1, 3], [2, 4]]
```
