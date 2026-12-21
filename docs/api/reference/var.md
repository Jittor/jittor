# jittor.var

`jittor.var(x, dim=None, dims=None, unbiased=False, keepdims=False, keepdim=None, correction=None)`

<!-- implementation -->

计算一组数据相对于均值的方差。原生 `jt.var` 默认把离均差平方和除以元素个数 `N`。要估计样本方差，可指定 `correction=1`。此函数与张量类型 [jt.Var](../var.md) 的大小写不同。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 数值张量。建议实数数据使用浮点数。复数数据采用偏差模长的平方。 |
| `dim` | int 或 None | `None` | 归约一个轴。`dim` 和 `dims` 都为 `None` 时计算全局方差。 |
| `dims` | tuple、list 或 None | `None` | 归约多个轴，传入非空、互不重复的轴序列。与 `dim` 同时指定会引发 `ValueError`。 |
| `unbiased` | bool | `False` | 未指定 `correction` 时，`False` 使用分母 `N`，`True` 使用 `N - 1`。 |
| `keepdims` | bool | `False` | 设为 `True` 后保留归约轴，长度为 1。 |
| `keepdim` | bool 或 None | `None` | 非 `None` 时覆盖 `keepdims`。 |
| `correction` | int、float 或 None | `None` | 显式指定时优先于 `unbiased`，分母为 `max(N - correction, 0)`。 |

## 返回值、形状和修正项

返回 `jt.Var`，每个分组得到一个方差。若输入为 `(B, C, H, W)`，取 `dims=(2, 3)` 后分组大小为 `H * W`，输出形状为 `(B, C)`，保留归约轴时为 `(B, C, 1, 1)`。全局方差默认是标量。

要得到有限结果，请确保分母为正。分母为零时，若离均差平方和也为零会得到 `NaN`，若平方和为正则可能得到无穷大。对非空实数分组，分母为正时，方差对每个元素的导数为 `2 * (x - mean) / denominator`。

## 与标准差和 Torch 兼容接口的区别

原生 [std](std.md) 固定按 `N - 1` 计算。要比较方差与标准差的平方，应对方差指定 `correction=1`。Torch 兼容接口 `torch.var` 默认修正项为 1，且不能同时指定 `unbiased` 和 `correction`。迁移时建议明确写出所需修正项。

## 示例

第一行的离均差平方和为 8。分母分别取 2 和 1，结果分别为 4 和 8。第二行两个数相同，方差为零。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1., 5.], [3., 3.]])
population = jt.var(x, dim=1, keepdims=True)
dx = jt.grad(population.sum(), x)
assert population.sync().location() == "cpu"
assert list(population.shape) == [2, 1] and population.tolist() == [[4.], [0.]]
assert dx.tolist() == [[-2., 2.], [0., 0.]]
sample = jt.var(x, dim=1, correction=1)
assert list(sample.shape) == [2] and sample.tolist() == [8., 0.]
assert jt.var(x, dim=1, unbiased=True).tolist() == sample.tolist()
```
