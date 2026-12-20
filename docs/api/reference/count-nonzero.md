# jittor.count_nonzero

`jittor.count_nonzero(input, dim=None)`

<!-- implementation -->

统计非零元素的数量。可用来检查特征图里有多少位置被激活，或计算布尔掩码中的有效样本数。每个非零元素只计一次，正数和负数都计入。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | jt.Var | 必填 | 要统计的数值或布尔张量。布尔值中只统计 `True`。 |
| `dim` | int、tuple、list 或 None | `None` | 默认统计整个输入。传入轴号或轴序列后分别统计每个分组，支持负轴号。 |

## 返回值与类型

返回整数 `jt.Var`。不指定轴时结果为标量。对形状 `(B, H, W)` 的输入，`dim=-1` 按行计数，得到 `(B, H)`。`dim=(1, 2)` 按样本计数，得到 `(B,)`。空组返回 0。

本接口没有 `keepdim` 和 `keepdims` 参数。若要沿两个空间轴计数并保留维度，可用 `jt.sum((x != 0).int32(), dims=(1, 2), keepdims=True)`。当前 CPU 实现对 `int32` 掩码求和。不同后端的计数类型可能不同，若计数可能超过 32 位范围，可先把掩码转成 `int64` 再调用 [sum](sum.md)。

## 判断规则与示例

判定条件为 `input != 0`。浮点数即使非常接近零也会计入，`NaN` 也会计入。若要忽略微小值，用 `jt.count_nonzero(jt.abs(x) > eps)`。该计数是离散结果，不提供输入梯度。需要非零位置的坐标时可用 [where](where.md)。

下面分别计算每个样本的非零元素和零元素个数，并按行统计非零数量。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[[0., -2.], [0., 3.]], [[1., 2.], [4., 0.]]])
active = jt.count_nonzero(x, dim=(1, 2)).sync()
zeros = jt.count_nonzero(x == 0, dim=(1, 2))
assert active.location() == "cpu" and list(active.shape) == [2]
assert active.tolist() == [2, 3] and zeros.tolist() == [2, 1]
assert (active + zeros).tolist() == [4, 4]
assert jt.count_nonzero(x, dim=-1).tolist() == [[1, 1], [2, 1]]
assert jt.count_nonzero(x).item() == 5
```
