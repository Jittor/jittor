# torch.var

`torch.var(input, dim=None, unbiased=None, keepdim=False, keepdims=None, correction=None, axis=None, **kwargs)`

<!-- implementation -->

计算各组的方差。每组先求均值，再将各值与均值之差的平方相加并除以修正后的元素数。要得到与输入单位相同的离散程度，可用 [`std`](torch-std.md)。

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

返回方差张量。默认得到零维张量。形状为 `(N, C, H, W)` 的输入沿 `dim=(2, 3)` 归约时，结果形状为 `(N, C)`，保留维度时为 `(N, C, 1, 1)`。复数输入按离均差的模平方计算，方差为实数。

每组包含 `n` 个元素，分母为 `max(0, n - correction)`。默认样本方差除以 `n - 1`，总体方差设置 `correction=0` 后除以 `n`。分母为零时，零平方和会得到 `NaN`，正平方和会得到正无穷。若还需要均值，请用 [`var_mean`](torch-var-mean.md)。

## 示例

比较同一批数据的样本方差和总体方差。第一行的均值为 2，两个偏差为 −1 和 1，平方和为 2。两种分母分别为 1 和 2。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 3.], [4., 8.]], device="cpu")
sample = torch.var(x, dim=1)
population = torch.var(x, dim=1, correction=0)
assert sample.sync().location() == population.sync().location() == "cpu"
assert tuple(sample.shape) == tuple(population.shape) == (2,)
assert sample.tolist() == [2.0, 8.0]
assert population.tolist() == [1.0, 4.0]
print(sample.tolist(), population.tolist())
```

```text
[2.0, 8.0] [1.0, 4.0]
```
