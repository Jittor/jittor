# torch.einsum

`torch.einsum(*args, **kwargs)`

<!-- implementation -->

用下标表达式指定各输入轴如何对齐、相乘、求和和重排。适合批量点积、提取对角线或组合多个张量。常规矩阵乘法也可以直接用 [`matmul`](torch-matmul.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 传入表达式及一个或多个操作数。也可交替传入张量和下标列表。 |
| `**kwargs` | 关键字参数 | 无 | 调用时按位置转交给原生 [`jittor.einsum`](einsum.md)。当前不提供 `out`、`dtype` 或 `optimize` 选项。 |

## 支持的写法

| 参数 | 类型 | 用法 |
|---|---|---|
| `equation` | str | 逗号分隔输入，`->` 右侧指定输出轴及其顺序。`...` 表示一组可广播维度。 |
| `*operands` | Tensor | 每个输入下标组对应一个张量。字符串写法也可以将全部张量放入一个元组或列表。建议统一类型与设备。 |
| 下标列表 | list 或 tuple | 另一种写法为 `einsum(x, [0, 1], w, [1, 2], [0, 2])`。每个整数下标须在 `[0, 52)`，也可用 `Ellipsis`。最后一个输出列表可省略。 |

## 返回值与轴规则

返回单个张量。不同输入的同名轴按长度相等或一侧为 1 的规则对齐。同一个输入中重复的下标表示取对角线，对应轴必须等长。显式输出中没有列出的下标会被求和。省略箭头时，省略号维度排在前面，其余只出现一次的字母按字母顺序排列。

| 表达式 | 输入形状 | 结果 |
|---|---|---|
| `ij->ji` | `(M, N)` | 转置为 `(N, M)` |
| `ii->i` | `(N, N)` | 长度 N 的对角线 |
| `bij,bj->bi` | `(B, M, K)` 和 `(B, K)` | 每批做矩阵向量乘法，输出 `(B, M)` |

## 示例：对每行的特征加权求和

保留样本下标 `b`，对特征下标 `f` 求和。两种下标写法得到相同结果。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 2.], [4., 3.]], device="cpu")
w = torch.tensor([2., -1.], device="cpu")
y = torch.einsum("bf,f->b", x, w)
again = torch.einsum(x, [0, 1], w, [1], [0])
assert y.sync().location() == "cpu" and tuple(y.shape) == (2,)
assert y.tolist() == again.tolist() == [0., 5.]
print(y.tolist())
```

```text
[0.0, 5.0]
```
