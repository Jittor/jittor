# torch.matmul

`torch.matmul(*args, **kwargs)`

<!-- implementation -->

计算向量、矩阵或一批矩阵的乘积。矩阵相乘时，将左侧每一行与右侧每一列相乘再求和。若右侧是同一组权重，可以让多个样本共享它。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 依次传入左、右两个张量，例如 `torch.matmul(x, weight)`。 |
| `**kwargs` | 关键字参数 | 无 | 兼容层接受第一个参数的 `input=` 写法，原生 [`jittor.matmul`](matmul.md) 的参数名为 `a` 和 `b`。当前不支持 `other=`、`out=` 或 `dtype=`。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `a` | Tensor | 必填 | 左操作数，至少一维。最后一轴的长度为 K。 |
| `b` | Tensor | 必填 | 右操作数。向量长度或矩阵倒数第二轴的长度须为 K。建议与左操作数使用相同的浮点类型和设备。 |

## 返回值与广播

返回乘积张量。两个向量相乘得到内积。若只有一个向量，临时补上的行轴或列轴在输出中去掉。

| 左侧 | 右侧 | 输出 |
|---|---|---|
| `(K,)` | `(K,)` | 标量 |
| `(M, K)` | `(K,)` | `(M,)` |
| `(K,)` | `(K, N)` | `(N,)` |
| `(B, M, K)` | `(K, N)` | `(B, M, N)` |
| `(B, 1, M, K)` | `(T, K, N)` | `(B, T, M, N)` |

只有矩阵轴之前的批次维度按广播规则对齐。K 必须严格相等。标量输入、内维不匹配或批次维度无法广播都会引发形状错误。两组三维矩阵一一相乘还可用 [`bmm`](torch-bmm.md)。

## 示例：为两个样本应用相同的权重

每行包含两个特征。权重的第一列计算和，第二列计算差。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[[4., 1.]], [[3., 5.]]], device="cpu")
weight = torch.tensor([[1., 1.], [1., -1.]], device="cpu")
y = torch.matmul(x, weight)
assert y.sync().location() == "cpu" and tuple(y.shape) == (2, 1, 2)
assert y.tolist() == [[[5., 3.]], [[8., -2.]]]
print(y.tolist())
```

```text
[[[5.0, 3.0]], [[8.0, -2.0]]]
```
