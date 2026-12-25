# torch.linalg.vector_norm

`torch.linalg.vector_norm(*args, **kwargs)`

<!-- implementation -->

把所有元素或指定轴上的元素视作一个向量，计算其长度。输入可以有任意多个轴。比如形状为 `(N, T, D)` 的特征，沿 `dim=-1` 求范数得到每个位置的向量长度，沿 `dim=(1, 2)` 则得到每条序列的整体长度。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 按 `input`、`ord`、`dim`、`keepdim` 的顺序传入。 |
| `**kwargs` | 关键字参数 | 无 | 选项转交给原生 [`jittor.linalg.vector_norm`](linalg-vector-norm.md)。当前不接受 `dtype` 或 `out`。需要提高计算精度时先转换输入类型。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 浮点或复数张量，按元素绝对值计算。第一个参数可用 `input=` 指定，原生名称为 `x`。 |
| `ord` | int 或 float | `2` | 范数阶数。默认计算欧氏长度。 |
| `dim` | int、整数元组或 None | `None` | 默认将整个张量展平。给出多个轴时，将这些轴一起视为一个向量。可使用负轴号。 |
| `keepdim` | bool | `False` | 默认移除参与归约的轴。设为 `True` 时保留这些轴且大小置为 1，便于与输入广播。 |

## 返回值与阶数

返回实数张量。对形状 `(N, T, D)` 的输入，`dim=-1, keepdim=True` 返回 `(N, T, 1)`，`dim=(1, 2)` 返回 `(N,)`。省略 `dim` 时返回单个范数，若同时设置 `keepdim=True` 则形状为 `(1, 1, 1)`。

| `ord` | 每个向量的结果 |
|---|---|
| `2` | 元素绝对值的平方和开平方。即使指定两个轴，仍合计这两个轴的所有元素。若需要矩阵最大奇异值，可用 `torch.linalg.matrix_norm(x, ord=2)`。 |
| `1` | 绝对值之和。 |
| `0` | 非零元素个数。通用实现先把非零掩码转为 `float32` 再求和。 |
| `float("inf")`、`float("-inf")` | 分别取最大和最小绝对值。 |
| 其他有限非零阶数 `p` | `sum(abs(x)**p)**(1/p)`。当 `p < 0` 且输入包含零时，中间幂运算可能产生无穷值。 |

## 示例：逐行计算和整体计算

两行的欧氏长度分别为 5 和 12。把两行一起当成一个向量时，整体长度为 13。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[3., -4.], [0., 12.]], device="cpu")
rows = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
whole = torch.linalg.vector_norm(x)
l1 = torch.linalg.vector_norm(x, ord=1, dim=(0, 1))
assert rows.sync().location() == "cpu" and tuple(rows.shape) == (2, 1)
assert rows.tolist() == [[5.], [12.]]
assert whole.item() == 13. and l1.item() == 19.
print(rows.tolist(), whole.item(), l1.item())
```

```text
[[5.0], [12.0]] 13.0 19.0
```
