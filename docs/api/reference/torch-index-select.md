# torch.index_select

`torch.index_select(input, dim, index, *, out=None)`

<!-- implementation -->

用同一组索引沿指定轴取出完整切片。可以从表格中选取若干列、按新顺序排列样本，或重复某条记录。若每一行需要不同的列索引，请用 [`gather`](torch-gather.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 数据源。输出默认沿用它的数据类型。 |
| `dim` | int | 必填 | 要选择的轴，负数从最后一轴向前计数。没有 `axis` 别名。 |
| `index` | 整数 Tensor | 必填 | 一维索引向量或单个标量索引，建议使用同设备的 `torch.int64`。索引从零开始，应小于所选轴的长度。 |
| `out` | Tensor 或 None | `None` | 仅限关键字。写入并返回该张量。若形状不同，按缓冲区类型转换结果再重新赋值。建议与输入同设备、同类型。 |

## 返回值与形状

对非标量输入返回同维数的张量，所选轴长度变为 `index.numel()`，其余轴保持不变。索引顺序和重复项都会保留。例如输入 `(B, T, D)` 沿轴 1 选择 K 个位置时，得到 `(B, K, D)`。

兼容层使用参数名 `index`，原生 [`jittor.index_select`](index-select.md) 使用 `indices`。兼容层还会将标量索引转换为长度为 1 的向量，因此选择单列时仍有列轴。高于一维的索引会引发 `IndexError`。若输入本身是标量，则可用轴 0 或 -1 和唯一索引 0，结果仍为标量。没有独立的 `dtype` 选项。

## 示例：按指定顺序选择整列

每行先取最后一列，再取第一列和最后一列。另用标量索引检查单列结果的形状。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 2., 3.], [4., 5., 6.]], device="cpu")
idx = torch.tensor([2, 0, 2], dtype=torch.int64, device="cpu")
y = torch.index_select(x, dim=-1, index=idx)
assert y.sync().location() == "cpu" and tuple(y.shape) == (2, 3)
assert y.tolist() == [[3., 1., 3.], [6., 4., 6.]]
single = torch.index_select(x, 1, torch.tensor(1, dtype=torch.int64, device="cpu"))
assert tuple(single.shape) == (2, 1) and single.tolist() == [[2.], [5.]]
print(y.tolist())
```

```text
[[3.0, 1.0, 3.0], [6.0, 4.0, 6.0]]
```
