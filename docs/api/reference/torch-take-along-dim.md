# torch.take_along_dim

`torch.take_along_dim(input, indices, dim=None)`

<!-- implementation -->

按索引张量指定的位置提取元素。指定轴时，兼容层先在其他轴上广播数据和索引，再调用 [`gather`](torch-gather.md)。这种方式可以让多个样本共享同一行索引。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 提供待选元素。 |
| `indices` | 整数 Tensor | 必填 | 沿选定轴的零基索引。建议使用同设备的 `torch.int64` 张量。可重复取同一个位置。关键字是 `indices`。 |
| `dim` | int 或 None | `None` | 省略时先分别展平输入和索引。指定轴时可用负轴号，且输入应至少有一维。 |

## 返回值与索引规则

结果沿用输入类型。当前没有 `out`、`axis` 或 `dtype` 选项。

- `dim=None` 时返回长度为 `indices.numel()` 的一维张量，索引范围为 `[0, input.numel())`。即便 `indices` 是矩阵，结果仍会展平。
- 指定 `dim` 时输入与索引的维数必须相同。所选轴的输出长度由 `indices.shape[dim]` 决定，索引值必须小于 `input.shape[dim]`。其他轴上两者大小须相等或有一侧为 1，否则引发 `RuntimeError`。
- 当前实现按 `dim % input.ndim` 归一化轴号。请使用有效轴号，越界值可能被绕回其他轴。

如果索引是 [`topk`](torch-topk.md) 返回的 `indices`，沿相同的轴取值可以还原对应的 `values`。

## 示例：同一份索引用于两行数据

形状 `(1, 2)` 的索引广播到两行，分别选择最后一列和第一列。省略轴时，相同索引只访问展平后的前几个元素。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[10., 20., 30.], [40., 50., 60.]], device="cpu")
idx = torch.tensor([[2, 0]], dtype=torch.int64, device="cpu")
columns = torch.take_along_dim(x, idx, dim=1)
flat = torch.take_along_dim(x, idx)
assert columns.sync().location() == "cpu" and tuple(columns.shape) == (2, 2)
assert columns.tolist() == [[30., 10.], [60., 40.]]
assert tuple(flat.shape) == (2,) and flat.tolist() == [30., 10.]
print(columns.tolist(), flat.tolist())
```

```text
[[30.0, 10.0], [60.0, 40.0]] [30.0, 10.0]
```
