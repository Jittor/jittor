# jittor.linspace

`jittor.linspace(start, end, steps)`

<!-- implementation -->

在两个端点之间均匀取指定数量的点，常用于生成插值系数、采样网格或逐步递减的调度值。`steps` 指点的总数。例如把区间分成四段，需要五个点。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `start` | int 或 float | 必填 | 起点。只有一个点时，结果只包含这个值。 |
| `end` | int 或 float | 必填 | 终点。可小于起点，此时按降序生成。当点数至少为 2 时包含终点。 |
| `steps` | int 或单元素 jt.Var | 必填 | 非负点数。张量参数会通过 `int(steps.item())` 读取，可能触发同步。 |

## 返回值与边界

返回形状为 `(steps,)` 的一维 `jt.Var`。原生签名没有 `dtype` 参数。

| 点数 | 行为 |
|---|---|
| `steps >= 2` | 间距为 `(end - start) / (steps - 1)`。普通 Python 数值在默认设置下生成 `float32` 序列。 |
| `steps == 1` | 返回 `jt.array([start])`。类型按起点推断，例如普通小整数起点会得到 `int32`。 |
| `steps == 0` | 返回长度为零的 `float32` 向量。 |
| `steps < 0` | 引发 `RuntimeError`。 |

## 端点精度

当至少有两个点时，最后一项直接使用转换为结果类型的 `end`。对于从 1 降到 0 的序列，最后一项就是 0。中间点仍受浮点舍入影响，比较时请使用容差。若希望控制步长并排除终点，请用 [arange](arange.md)。

## 示例

生成从 1 降到 0 的四个权重，把起始值 9 线性衰减到 0。检查内部点的容差以及单点和空序列。

```python
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
weights = jt.linspace(1., 0., 4).sync()
assert weights.location() == "cpu"
assert list(weights.shape) == [4] and str(weights.dtype) == "float32"
assert weights.tolist()[-1] == 0.
np.testing.assert_allclose((weights * 9.).numpy(), [9., 6., 3., 0.], atol=1e-6)
single = jt.linspace(2, 9, 1)
assert str(single.dtype) == "int32" and single.tolist() == [2]
empty = jt.linspace(2., 9., 0)
assert list(empty.shape) == [0] and str(empty.dtype) == "float32"
```
