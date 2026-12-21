# jittor.arange

`jittor.arange(start=0, end=None, step=1, dtype=None)`

<!-- implementation -->

按固定步长生成一维等差数列。适合给序列创建位置编号或按指定间隔抽取样本。只传一个参数时，它是停止值，例如 `jt.arange(4)` 生成 `[0, 1, 2, 3]`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `start` | int、float 或单元素 jt.Var | `0` | 传入 `end` 时表示首项。若 `end=None`，将此值作为停止值并从 0 开始。 |
| `end` | int、float、单元素 jt.Var 或 None | `None` | 停止边界，序列不包含该边界。 |
| `step` | int、float 或单元素 jt.Var | `1` | 非零步长。递增用正数，递减用负数。 |
| `dtype` | str、Jittor 类型转换函数或 None | `None` | 结果类型。默认情况下，普通整数参数生成 `int32`，任一边界或步长为浮点数时生成 `float32`。 |

## 返回值与长度

返回一维 `jt.Var`。第 `i` 项按 `start + i * step` 计算，`i` 从 0 开始。正步长要求各项小于 `end`，负步长要求各项大于 `end`。起点与停止值相同时，结果形状为 `(0,)`。步长必须与区间方向相符。当前实现用整除计算长度，传入 Python 数值 `step=0` 会引发 `ZeroDivisionError`，方向不符时也可能产生非法长度。

## 类型与精度

- 要生成超过有符号 32 位范围的整数编号，请在创建时传 `dtype='int64'`。整数参数会按 64 位计算，事后再转换可能已经发生溢出。
- 浮点边界或步长可能带来舍入误差，影响末项和长度。`dtype='float64'` 可提高数值计算精度。若关键要求是固定点数且包含终点，请用 [linspace](linspace.md)。
- 张量形式的边界和步长会通过 `.item()` 读成 Python 数值，可能触发同步。输出不保留从这些参数传递梯度的路径。

## 示例

创建从零开始的位置编号、倒序编号和四分之一间隔的采样点，再验证大整数编号的精度。

```python
import jittor as jt

jt.flags.use_cuda = 0
positions = jt.arange(4).sync()
assert positions.location() == "cpu" and str(positions.dtype) == "int32"
assert positions.tolist() == [0, 1, 2, 3]
assert jt.arange(5, -1, -2).tolist() == [5, 3, 1]
quarter = jt.arange(0, 1, 0.25)
assert str(quarter.dtype) == "float32"
assert quarter.tolist() == [0., 0.25, 0.5, 0.75]
start = 2**40
ids = jt.arange(start, start + 6, 2, dtype="int64")
assert ids.tolist() == [start, start + 2, start + 4]
assert jt.arange(0).numel() == 0
```
