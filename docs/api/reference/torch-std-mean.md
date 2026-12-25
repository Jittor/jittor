# torch.std_mean

`torch.std_mean(input, dim=None, unbiased=None, keepdim=False, correction=None, out=None, **kwargs)`

<!-- implementation -->

同时计算每组的[标准差](torch-std.md)和[算术平均值](torch-mean.md)。返回顺序为标准差在前、均值在后。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 浮点或复数张量。整数观测值请先转为浮点数。 |
| `dim` | int、整数序列、bool 或 None | `None` | 默认归约所有元素。支持负轴号和多个轴。若传入布尔值，按旧式全局归约的 `unbiased` 处理，此时不能再指定 `unbiased`。 |
| `unbiased` | bool 或 None | `None` | 旧式修正开关。`True` 对应 `correction=1`，`False` 对应 `correction=0`。 |
| `keepdim` | bool | `False` | 设为 `True` 时，两个结果都保留长度为 1 的归约轴。 |
| `correction` | 数值或 None | `None` | 从每组元素数中减去的值。两种修正参数均省略时取 1。与 `unbiased` 同时传入非空值会引发 `RuntimeError`。 |
| `out` | 两个 Tensor 组成的元组或 None | `None` | 按 `(标准差, 均值)` 顺序写入并返回两个目标张量。请为两项分别准备形状和类型合适的张量。 |
| `**kwargs` | 关键字参数 | 无 | 支持 `keepdims` 别名。提供非空值时覆盖 `keepdim`。其他额外关键字（包括 `axis` 和 `dtype`）不生效。 |

## 返回值与形状

返回 `(std, mean)`。输入形状为 `(B, T, D)` 时，`dim=1` 让两个结果都具有形状 `(B, D)`。设置 `keepdim=True` 后都为 `(B, 1, D)`。默认返回两个零维张量。复数输入的标准差为实数，均值可为复数。

对包含 `N` 个观测值的组，标准差是离均差模平方和除以 `max(0, N - correction)` 后的平方根。修正量只影响标准差。单个有限观测值在默认修正下的标准差为 `NaN`，均值仍是该值。

## 示例

按行计算总体标准差与均值。第一行的两个值分别比均值小 2、大 2，第二行没有波动。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[2., 6.], [5., 5.]], device="cpu")
spread, avg = torch.std_mean(x, dim=1, correction=0, keepdim=True)
assert spread.sync().location() == avg.sync().location() == "cpu"
assert tuple(spread.shape) == tuple(avg.shape) == (2, 1)
assert spread.tolist() == [[2.0], [0.0]]
assert avg.tolist() == [[4.0], [5.0]]
print(spread.tolist(), avg.tolist())
```

```text
[[2.0], [0.0]] [[4.0], [5.0]]
```
