# torch.std

`torch.std(input, dim=None, unbiased=None, keepdim=False, keepdims=None, correction=None, axis=None, **kwargs)`

<!-- implementation -->

计算标准差，即[方差](torch-var.md)的非负平方根。标准差与观测值的单位相同，适合比较不同组的波动大小。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 浮点或复数张量。整数观测值请先转换为浮点数。 |
| `dim` | int、整数序列或 None | `None` | 默认归约所有元素。可用负轴号，也可用元组或列表指定多个不同的轴。 |
| `unbiased` | bool 或 None | `None` | 旧式开关。`True` 对应 `correction=1`，`False` 对应 `correction=0`。 |
| `keepdim` | bool | `False` | 设为 `True` 时保留归约轴，将这些轴的长度设为 1。 |
| `keepdims` | bool 或 None | `None` | 兼容别名。它和 `keepdim` 任一为真时都会保留归约轴。 |
| `correction` | 数值或 None | `None` | 从每组元素数中减去的值。与 `unbiased` 均省略时取 1。两者都指定非空值会引发 `RuntimeError`。 |
| `axis` | int、整数序列或 None | `None` | 归约轴的别名。给出非空值时优先于 `dim`。 |
| `**kwargs` | 关键字参数 | 无 | 当前实现不读取其他关键字。`dtype` 不会改变计算类型，`out` 不会被写入。 |

## 返回值与形状

返回每组的标准差张量。形状为 `(B, T, D)` 的输入沿 `dim=1` 归约得到 `(B, D)`，设置 `keepdim=True` 后得到 `(B, 1, D)`。默认归约所有元素，返回零维张量。对复数输入使用与均值之差的模平方，结果为实数。

一组有 `N` 个值时，先把离均差平方和除以 `max(0, N - correction)`，再开平方。默认修正下，只有一个值的组会得到 `NaN`。若这一个值就是完整总体，使用 `correction=0` 可得到 0。需要同时得到均值时可用 [`std_mean`](torch-std-mean.md)。

## 示例

按行计算样本标准差。两行的离均差平方和分别是 2 和 8，默认分母都是 `3 - 1 = 2`，开平方后得到 1 和 2。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 2., 3.], [2., 4., 6.]], device="cpu")
spread = torch.std(x, dim=-1, keepdim=True)
assert spread.sync().location() == "cpu"
assert tuple(spread.shape) == (2, 1)
assert spread.tolist() == [[1.0], [2.0]]
print(spread.tolist())
```

```text
[[1.0], [2.0]]
```
