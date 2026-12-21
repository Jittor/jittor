# jittor.Var.var

`jittor.Var.var(x, dim=None, dims=None, unbiased=False, keepdims=False, keepdim=None, correction=None)`

<!-- implementation -->

计算一组数值相对平均值的离散程度。默认计算总体方差，每组的离差平方和除以元素数 N。需要用样本估计总体方差时，可传 `unbiased=True` 或 `correction=1`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 输入张量，调用 `x.var(...)` 时自动传入。建议使用浮点数据。 |
| `dim` | int 或 None | `None` | 归约一个轴，负数从末轴向前计数。 |
| `dims` | 整数序列或 None | `None` | 一次归约多个轴，建议使用非空且不重复的轴序列。与 `dim` 不能同时指定。 |
| `unbiased` | bool | `False` | 开启时使用分母 `N-1`，默认使用 N。 |
| `keepdims` | bool | `False` | 是否保留所有归约轴，并将这些轴的长度设为 1。 |
| `keepdim` | bool 或 None | `None` | 传入布尔值时覆盖 `keepdims`。 |
| `correction` | int、float 或 None | `None` | 指定后优先于 `unbiased`，分母取 `max(0, N-correction)`。 |

## 返回值与分母

返回 `jt.Var`。N 是所有被归约轴长度的乘积。`dim` 和 `dims` 都省略时，比较全部元素并默认返回标量。对形状为 `(B, H, W)` 的输入调用 `x.var(dims=(1, 2), keepdims=True)`，结果形状为 `(B, 1, 1)`，每组有 `H*W` 个元素。

复数输入使用偏差的模平方，得到实数方差。请确保有效分母大于零，否则可能出现 NaN 或无穷大。要与 [std](var-std.md) 的平方比较，请选用 `correction=1`。单轴调用时建议把校正项写成关键字，避免把位置参数误传给 `dims`。

## 示例

第一行离差平方和为 8。分母为 3 时得到总体方差 `8/3`，分母为 2 时得到样本方差 4。第二行是常量，两种结果均为零。

```python
import jittor as jt

jt.flags.use_cuda = 0
import numpy as np

x = jt.array([[1., 3., 5.], [4., 4., 4.]])
population = x.var(dim=1)
sample = x.var(dim=1, correction=1, keepdims=True)
assert population.sync().location() == sample.sync().location() == "cpu"
assert tuple(population.shape) == (2,) and tuple(sample.shape) == (2, 1)
np.testing.assert_allclose(population.numpy(), [8. / 3., 0.], atol=1e-6)
np.testing.assert_allclose(sample.numpy(), [[4.], [0.]], atol=1e-6)
np.testing.assert_allclose(sample.numpy(), x.var(dim=1, unbiased=True, keepdim=True).numpy())
print(sample.tolist())
```
