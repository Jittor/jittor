# torch.Tensor.sum

`torch.Tensor.sum(*a, **k)`

<!-- implementation -->

对张量的全部元素或指定轴求和。`x.sum(dim=1)` 与 [`torch.sum(x, dim=1)`](torch-sum.md) 使用同一套稠密张量归约逻辑。调用方法时 `x` 自动作为 `self` 传入。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*a` | 位置参数 | 无 | 可依次传入 `dim`、`keepdim`，例如 `x.sum(-1, True)`。只传数据类型也可指定全局求和的类型。 |
| `**k` | 关键字参数 | 无 | 可按下表指定轴、保留维度、累加类型和输出。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `dim` | int、整数序列或 None | `None` | 默认归约所有轴，负数从最后一轴向前数。也可用 `axis` 或 `dims`，优先级从高到低为 `dims`、`dim`、`axis`。 |
| `keepdim` | bool | `False` | 保留每个被归约的轴，大小为 1。兼容别名 `keepdims` 的优先级较低。 |
| `dtype` | torch.dtype 或 None | `None` | 求和前先转换输入。缩小累加类型可能造成溢出。 |
| `out` | Tensor 或 None | `None` | 此方法支持写入并返回输出张量。未指定类型时采用 `out.dtype`，显式 `dtype` 与之冲突会引发 `RuntimeError`。 |

## 返回值与形状

`x.sum()` 返回零维张量，可用 `.item()` 读取。输入形状为 `(B, T, D)` 时，`x.sum(1)` 得到 `(B, D)`，`x.sum((1, 2), True)` 得到 `(B, 1, 1)`。标量输入接受轴 0 或 -1，结果仍为标量。

省略 `dtype` 和 `out` 时，布尔值和常见整数会在累加前提升为 `torch.int64`。对条件掩码求和即可统计真值数量。若要对所有元素取平均，可用 [`x.mean()`](torch-tensor-mean.md)。

## 示例：按列统计正数个数

保留第 0 轴使每列的计数排成一行，再用全局求和检查总数。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[2., 0., -1.], [4., 3., -2.]], device="cpu")
positive = x > 0
counts = positive.sum(0, True)
assert counts.sync().location() == "cpu" and counts.dtype == torch.int64
assert tuple(counts.shape) == (1, 3) and counts.tolist() == [[2, 1, 0]]
assert positive.sum().item() == 3
print(counts.tolist())
```

```text
[[2, 1, 0]]
```
