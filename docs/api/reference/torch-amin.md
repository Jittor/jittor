# torch.amin

`torch.amin(input, dim=None, keepdim=False, keepdims=None, axis=None)`

<!-- implementation -->

同时沿一个或多个轴找最小值。例如一批距离矩阵的形状为 `(B, M, N)`，沿后两轴归约可得到每个样本中最近一对点的距离。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 用于比较的实数张量。每个归约轴都必须非空。 |
| `dim` | int、整数元组或 None | `None` | 指定一个轴或同时归约多个轴。允许负轴号，默认比较全部元素。 |
| `keepdim` | bool | `False` | 让每个归约轴的长度变为 1，便于把结果广播回输入。 |
| `keepdims` | bool 或 None | `None` | 兼容拼写。传入布尔值时覆盖 `keepdim`。 |
| `axis` | int、整数元组或 None | `None` | 兼容层提供的别名。指定非空值时覆盖 `dim`。 |

## 返回值与形状

返回一个包含最小值的 `torch.Tensor`。默认移除被归约的轴，全部归约得到形状为 `()` 的标量张量。保留轴时，输入和输出的秩相同。

若还需沿一个轴返回下标，使用 [torch.min](torch-min.md) 的 `dim` 调用形式，按 `values, indices` 的顺序解包。`torch.amin` 支持多轴归约，不接受另一个张量做逐元素比较，也没有 `out` 参数。浮点输入存在并列最小值时，反向传播在这些位置之间平均分配梯度。

## 示例

对两张距离矩阵分别取最小值。保留两个归约轴后，结果形状为 `(2, 1, 1)`，可直接从每张矩阵中减去该样本的最小值。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[[5., 2.], [3., 7.]], [[8., 6.], [4., 9.]]], device="cpu")
low = torch.amin(x, dim=(1, 2), keepdim=True)
assert low.sync().location() == "cpu" and tuple(low.shape) == (2, 1, 1)
assert low.tolist() == [[[2.]], [[4.]]]
assert (x - low).tolist() == [[[3., 0.], [1., 5.]], [[4., 2.], [0., 5.]]]
print(low.tolist())
```
