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
| 形状为 `S` 的张量 | 在首维堆叠成形状为 `(B, *S)` 的张量。混合类型遵循 Torch 类型提升规则。 |
| NumPy 数值数组或标量 | 合成对应类型的张量。混合类型的数值数组按张量规则提升类型。 |
| Python `bool`、`int`、`float` | 同类型样本分别合成 `torch.bool`、`torch.int64`、`torch.float64` 张量。首个值为整数或布尔值时，根据整批数据推断类型。例如 `[1, 2.5]` 使用默认浮点类型。 |
| 映射 | 按第一条记录的键递归合批，尽量保留映射类型。后续记录缺键会引发 `KeyError`。 |
| 序列 | 按位置递归合批。长度不一致会引发 `RuntimeError`。普通元组和 range 变为列表，具名元组及可重建的序列保留类型。 |
| 字符串或字节串 | 原样返回这一组值。 |
| 不支持的对象、NumPy 字符串数组或对象数组 | 引发 `TypeError`。可自定义 `collate_fn` 处理这些样本。 |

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
