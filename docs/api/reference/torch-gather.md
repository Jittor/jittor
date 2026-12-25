# torch.gather

`torch.gather(*args, **kwargs)`

<!-- implementation -->

按照索引张量为每个输出位置选择一个输入元素。指定的轴使用索引张量提供的坐标，其余轴沿用输出位置本身的坐标。例如可以给每条样本提供不同的类别编号，提取对应的分数。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 依次传入 `input`、`dim`、`index`。 |
| `**kwargs` | 关键字参数 | 无 | 可按下表名称传参。`sparse_grad` 和 `out` 请使用关键字。没有 `axis` 或 `dtype` 选项。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 数据源，至少一维。原生 [`jittor.gather`](gather.md) 的参数名为 `x`。 |
| `dim` | int | 必填 | 从索引张量读取坐标的轴，支持负轴号。 |
| `index` | 整数 Tensor | 必填 | 每项须落在 `[0, input.shape[dim])`。建议使用同设备的 `torch.int64` 张量。可多次选择同一位置。 |
| `sparse_grad` | bool | `False` | 当前兼容层接收后忽略该关键字。设为 `True` 不会启用稀疏梯度。 |
| `out` | Tensor 或 None | `None` | 写入并返回该张量。若形状不符，先将结果转成缓冲区类型再重新赋值。建议与输入同设备、同类型。 |

## 返回值与索引形状

默认返回与 `index` 同形状、与 `input` 同类型的张量。非空索引必须与输入维数相同，且除 `dim` 以外的轴长不能超过输入对应长度。两个张量不会自动广播。空索引返回相应形状的空张量。

对于二维输入，沿轴 1 选择时，`result[i, j] = input[i, index[i, j]]`。若所有行都使用同一列号列表，直接用 [`index_select`](torch-index-select.md) 更方便。

## 示例：各行选取不同的列

第一行取第 2 和第 0 列，第二行重复取第 1 列。列号从零开始。

```python
from jittor.compat.shim import activate
activate()
import torch

scores = torch.tensor([[4., 7., 2.], [8., 5., 6.]], device="cpu")
idx = torch.tensor([[2, 0], [1, 1]], dtype=torch.int64, device="cpu")
picked = torch.gather(scores, dim=1, index=idx)
assert picked.sync().location() == "cpu" and tuple(picked.shape) == (2, 2)
assert picked.dtype == scores.dtype and picked.tolist() == [[2., 4.], [5., 5.]]
print(picked.tolist())
```

```text
[[2.0, 4.0], [5.0, 5.0]]
```
