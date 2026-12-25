# jittor.Var.argmin

`jittor.Var.argmin(x, dim: int, keepdims: bool = False, keepdim=None)`

<!-- implementation -->

同时取得最小元素的下标和数值。若每一行存放某个查询到各候选点的距离，沿列比较就能得到最近候选的编号和距离。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 输入张量。调用 `x.argmin(...)` 时自动传入。 |
| `dim` | int | 必填 | 指定一个比较轴。负轴号从末尾开始计数。 |
| `keepdims` | bool | `False` | 是否让两个结果都保留长度为 1 的归约轴。 |
| `keepdim` | bool 或 None | `None` | 非空时覆盖 `keepdims`，建议只使用一种拼写。 |

## 返回值与下标

按 `indices, values = x.argmin(dim)` 解包。第一项是从零开始的 `int32` 下标，第二项是对应的最小值，类型与输入相同。两个张量形状一致。对形状为 `(B, C)` 的输入沿末轴归约，默认得到 `(B,)`，保留轴后为 `(B, 1)`。

下标沿指定轴计数。CPU 上遇到多个相等的有限最小值时选第一个。指定的轴越界或该轴长度为 0 时抛出 `IndexError`。只关心数值时可用 [min](var-min.md)。

全局搜索时先调用 [flatten](var-flatten.md)，再用 `x.flatten().argmin(0)`。当前 `argmin` 没有为 `dim=None` 实现自动展平。

## 示例

分别选出两个查询的最近候选，再用展平后的下标核对全局最小距离。

```python
import jittor as jt

jt.flags.use_cuda = 0
distances = jt.array([[7., 3., 4.], [6., 5., 1.]])
ids, values = distances.argmin(dim=1)
assert ids.sync().location() == "cpu"
assert tuple(ids.shape) == tuple(values.shape) == (2,)
assert ids.tolist() == [1, 2] and values.tolist() == [3., 1.]
index, value = distances.flatten().argmin(0)
assert index.item() == 5 and value.item() == 1.
print(ids.tolist(), values.tolist())
```
