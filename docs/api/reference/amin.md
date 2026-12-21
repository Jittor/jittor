# jittor.amin

`jittor.amin(input, dim=None, keepdim=False, keepdims=None)`

<!-- implementation -->

沿一个或多个轴取得最小值。保留归约轴后，可以把每组的最小值直接从原数据中减去。例如从一批传感器读数中为每个传感器分别扣除最低读数。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | jt.Var | 必填 | 要比较的实数张量。每个参与归约的轴须有至少一个元素。 |
| `dim` | int、tuple、list 或 None | `None` | 默认比较全部元素。多个轴通过同一个 `dim` 参数传入，例如 `(0, 2)`。支持负轴号。 |
| `keepdim` | bool | `False` | 默认删除所选轴。设为 `True` 后各选中轴长度为 1。 |
| `keepdims` | bool 或 None | `None` | 非 `None` 时覆盖 `keepdim`。 |

## 返回值与轴的选择

返回只含最小值的 `jt.Var`。假设形状为 `(B, C, T)`，分别表示批次、传感器和时间。

| 调用 | 结果形状 | 含义 |
|---|---|---|
| `jt.amin(x, dim=-1)` | `(B, C)` | 各样本中每个传感器的最低读数 |
| `jt.amin(x, dim=(0, 2), keepdim=True)` | `(1, C, 1)` | 各传感器跨样本和时间的最低读数 |
| `jt.amin(x)` | `()` | 全部读数中的最小值 |

原生实现调用 [min](min.md)。用 `dim=(0, 2)` 可一次求两个轴上的最小值。若需要某个轴上的下标和数值，用 [argmin](argmin.md)。空组没有可选的最小值，归约长度为 0 的轴会报错。

## 梯度与示例

对两个不相邻的轴同时求最小值。第一个传感器的最低值在两个样本中各出现一次，这两个位置各分得一半梯度。第二个传感器只有一个最低值。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[[1., 4.], [8., 6.]], [[3., 1.], [5., 7.]]])
baseline = jt.amin(x, dim=(0, 2), keepdim=True)
dx = jt.grad(baseline.sum(), x)
assert baseline.sync().location() == "cpu"
assert list(baseline.shape) == [1, 2, 1] and baseline.tolist() == [[[1.], [5.]]]
assert (x - baseline).tolist() == [[[0., 3.], [3., 1.]], [[2., 0.], [0., 2.]]]
assert dx.tolist() == [[[0.5, 0.], [0., 0.]], [[0., 0.5], [1., 0.]]]
```
