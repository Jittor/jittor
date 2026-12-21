# torch.bmm

`torch.bmm(*args, **kwargs)`

<!-- implementation -->

把两批矩阵按批次编号配对相乘。例如每条样本使用不同的投影矩阵时，可把两批输入分别堆在第 0 轴上，一次完成计算。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 按 `input`、`mat2` 的顺序传入两个张量。 |
| `**kwargs` | 关键字参数 | 无 | 可用下表中的名称指定输入和输出。没有独立的 `dtype` 或 `out_dtype` 选项。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 左侧矩阵，常用形状为 `(B, M, K)`。 |
| `mat2` | Tensor | 必填 | 右侧矩阵，常用形状为 `(B, K, N)`。请与左侧使用相同的浮点类型和设备。 |
| `out` | Tensor 或 None | `None` | 用关键字提供。兼容层写入并返回同一张量。若形状不同会按输出缓冲区类型转换结果并重新赋值。 |

## 返回值与形状

对上述三维输入返回形状为 `(B, M, N)` 的张量。第 `i` 项为 `torch.matmul(input[i], mat2[i])`，不同批次之间不会互相求和。内维 K 必须相等。

原生 [`jittor.bmm`](bmm.md) 先检查两个张量都超过二维，再交给原生矩阵乘法，因此也可能接受更多批次维或可广播的批次大小。需要明确使用批次广播，或有一侧是二维矩阵时，建议用 [`matmul`](torch-matmul.md)。

## 示例：每条样本用不同的系数

第一组求两个数的和，第二组求差。结果写入预先分配的张量。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[[3., 1.]], [[3., 1.]]], device="cpu")
w = torch.tensor([[[1.], [1.]], [[1.], [-1.]]], device="cpu")
out = torch.zeros((2, 1, 1), device="cpu")
y = torch.bmm(input=x, mat2=w, out=out)
assert y is out and y.sync().location() == "cpu"
assert tuple(y.shape) == (2, 1, 1) and y.tolist() == [[[4.]], [[2.]]]
print(y.tolist())
```

```text
[[[4.0]], [[2.0]]]
```
