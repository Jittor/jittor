# torch.Tensor.mean

`torch.Tensor.mean(*a, **k)`

<!-- implementation -->

计算张量的算术平均值。`x.mean()` 将所有元素的总和除以元素个数。对于普通稠密张量，[`torch.mean(x)`](torch-mean.md) 使用同一实现。方法调用自动传入 `self`，直接在括号内指定归约选项。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*a` | 位置参数 | 无 | 按 `dim`、`keepdim` 的顺序传入。也可只传一个 `torch.dtype`，计算指定类型的全局平均值。 |
| `**k` | 关键字参数 | 无 | 可按下表指定归约轴、保留维度、计算类型和输出。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `dim` | int、整数序列或 None | `None` | 默认对全部元素取平均。支持负轴号。别名与主参数的优先级从高到低为 `dims`、`dim`、`axis`。 |
| `keepdim` | bool | `False` | 为真时被归约的轴长度变成 1，保留其位置。也接受优先级较低的 `keepdims`。 |
| `dtype` | torch.dtype 或 None | `None` | 先将输入转换为指定的浮点或复数类型。显式指定整数类型会引发 `RuntimeError`。 |
| `out` | Tensor 或 None | `None` | 写入并返回给定张量。若省略 `dtype`，则采用 `out.dtype`。两者同时传入时类型必须一致。 |

## 返回值与分母

默认返回零维张量。沿指定轴取平均时，分母为这些轴长度的乘积。例如形状 `(B, T, D)` 的张量调用 `x.mean(dim=(1, 2))` 后得到 `(B,)`，每项的分母为 `T * D`。若设置 `keepdim=True` 则得到 `(B, 1, 1)`。

建议使用浮点输入，或对整数数据显式指定浮点 `dtype`。填充位置的零也会计入分母。要排除这些位置，可用 [`sum`](torch-tensor-sum.md) 汇总有效项，再除以有效项数，并单独处理有效项数为零的情况。

## 示例：对每个样本的两个轴取平均

两个样本分别各含四个整数观测值。保留维度后，均值可以直接与输入广播。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[[1, 2], [3, 4]], [[3, 5], [7, 9]]], device="cpu")
avg = x.mean(dim=(1, 2), keepdim=True, dtype=torch.float32)
assert avg.sync().location() == "cpu" and avg.dtype == torch.float32
assert tuple(avg.shape) == (2, 1, 1)
assert avg.tolist() == [[[2.5]], [[6.]]]
print(avg.tolist())
```

```text
[[[2.5]], [[6.0]]]
```
