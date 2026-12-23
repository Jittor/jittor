# jittor.std

`jittor.std(x, dim=None, keepdim=False, keepdims=None)`

<!-- implementation -->

计算样本标准差，衡量一组观测值偏离均值的程度。标准差与原始数据的单位相同。原生实现固定使用 `N - 1` 作为分母，其中 `N` 是每组的元素个数。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 输入观测值，推荐使用浮点张量。复数输入使用偏差模长的平方。 |
| `dim` | int 或 None | `None` | 默认合并所有元素。指定一个轴时沿该轴计算，可用负轴号。 |
| `keepdim` | bool | `False` | 设为 `True` 时，每个归约轴都保留，长度为 1。 |
| `keepdims` | bool 或 None | `None` | 非 `None` 时覆盖 `keepdim`。 |

## 计算与返回值

返回 `jt.Var`。对均值为 `m` 的一组实数，结果为 `sqrt(sum((x - m) ** 2) / (N - 1))`。输入形状为 `(B, T, D)` 时，沿 `dim=1` 得到 `(B, D)`，保留轴后得到 `(B, 1, D)`。当 `dim=None` 时，默认返回形状为 `()` 的标量。对这个三维输入，设置 `keepdim=True` 会保留全部三个轴，输出形状为 `(1, 1, 1)`。

## 修正项和梯度

- 原生 `jt.std` 不接受 `unbiased`、`correction` 或 `dims`。若希望分母为 `N`，可使用 `jt.var(x, dim=1, correction=0).sqrt()`。多轴方差可通过 [var](var.md) 的 `dims` 指定。Torch 兼容层的 `torch.std` 另有修正项选项。
- 每组应至少有两个观测值。只有一个值时会出现 `0/0`。对于至少两个相同的观测值，标准差为 0，原生反向在零方差处返回零梯度。
- 当标准差 `s > 0` 时，实数输入的单项导数为 `(x - m) / ((N - 1) * s)`。用标准差做归一化时，注意为常量组处理零分母。

## 示例

第一行的均值为 3，离均差平方和为 8，样本标准差为 2。第二行是常量，梯度全为零。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1., 3., 5.], [4., 4., 4.]])
s = jt.std(x, dim=1, keepdim=True)
dx = jt.grad(s.sum(), x)
assert s.sync().location() == "cpu" and list(s.shape) == [2, 1]
assert s.tolist() == [[2.], [0.]]
assert dx.tolist() == [[-0.5, 0., 0.5], [0., 0., 0.]]
assert jt.var(x, dim=1, correction=1).tolist() == [4., 0.]
assert tuple(jt.std(x, keepdims=True).shape) == (1, 1)
```
