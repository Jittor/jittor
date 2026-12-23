# jittor.Var.std

`jittor.Var.std(x, dim=None, keepdim=False, keepdims=None)`

<!-- implementation -->

计算样本标准差。每组有 N 个元素时，先把各元素与组内均值之差的平方相加，再除以 `N-1` 并开平方。结果与输入使用相同的计量单位，便于描述观测值围绕均值的波动。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 输入张量，调用 `x.std(...)` 时自动传入。建议使用浮点数据。 |
| `dim` | int 或 None | `None` | 指定一个归约轴。默认将整个张量作为一组。 |
| `keepdim` | bool | `False` | 设为 `True` 时，每个归约轴都保留，长度为 1。 |
| `keepdims` | bool 或 None | `None` | 传入布尔值时覆盖 `keepdim`。 |

## 返回值与校正

返回 `jt.Var`。对形状为 `(B, C)` 的张量使用 `x.std(1)` 得到 `(B,)`，使用 `x.std(1, keepdim=True)` 得到 `(B, 1)`。当 `dim=None` 时，`x.std()` 返回形状为 `()` 的标量。对同一个二维输入，`x.std(keepdim=True)` 保留两个轴，输出形状为 `(1, 1)`。

每组至少要有两个观测值才能得到有意义的样本标准差。复数输入使用偏差的模平方。该方法固定使用分母 `N-1`，而 [var](var-var.md) 默认使用 N。若要计算总体标准差，可以写 `x.var(dim=1).sqrt()`。同时归约多个轴时可用 `x.var(dims=(1, 2), correction=1).sqrt()` 计算样本标准差。

## 示例

第一行的均值为 3，离差平方和为 8，除以 2 后开平方得到 2。第二行所有观测值相同，标准差为 0。

```python
import jittor as jt

jt.flags.use_cuda = 0
import numpy as np

x = jt.array([[1., 3., 5.], [4., 4., 4.]])
s = x.std(dim=1, keepdim=True)
assert s.sync().location() == "cpu" and tuple(s.shape) == (2, 1)
np.testing.assert_allclose(s.numpy(), [[2.], [0.]], atol=1e-6)
overall = x.std()
assert tuple(overall.shape) == ()
np.testing.assert_allclose(overall.item(), np.std(x.numpy(), ddof=1), atol=1e-6)
retained = x.std(keepdim=True)
assert tuple(retained.shape) == (1, 1)
np.testing.assert_allclose(retained.numpy(), np.std(x.numpy(), ddof=1, keepdims=True), atol=1e-6)
print(s.tolist())
```
