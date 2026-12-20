# jittor.where

`jittor.where(condition=None, x=None, y=None, dtype=None, **kwargs)`

<!-- implementation -->

只给条件时，查找所有满足条件的位置。同时提供 `x` 和 `y` 时，按条件逐项选择两组数据。前一种用法得到坐标，后一种用法得到值。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `condition` | jt.Var | `None` | 调用时需提供条件张量，通常是比较运算产生的布尔张量。坐标查询将非零元素视为真。 |
| `x` | jt.Var、数值或 None | `None` | 条件为真时取的值。查询坐标时省略，也可在此位置传入类型字符串。 |
| `y` | jt.Var、数值或 None | `None` | 条件为假时取的值。选择数值时须和 `x` 一起提供。 |
| `dtype` | str 或 Jittor 类型转换函数或 None | `None` | 只用于指定坐标类型。默认坐标为 `int64`。给数值选择传此参数会引发 `TypeError`。 |
| `**kwargs` | 关键字参数 | 空字典 | 可用 `cond=...` 代替 `condition=...`。重复提供条件或传入未知关键字会引发 `TypeError`。 |

## 坐标查询

对有 `D` 个轴的非标量条件，`jt.where(condition)` 返回 `D` 个一维索引张量，每个长度都等于真值个数。二维条件可解包成 `rows, cols`，第 `i` 个匹配位置为 `(rows[i], cols[i])`。一维条件也要用 `indices, = jt.where(condition)` 或取返回值的第 0 项。条件为空或全部为假时，各坐标向量长度为 0。坐标数量取决于实际数据，读取长度可能需要同步。

## 逐项选择与梯度

`jt.where(condition, x, y)` 返回三者广播后形状的 `jt.Var`。例如条件形状为 `(B, 1)`，两个分支形状均为 `(B, C)`，则按整行选择。某个广播后的轴长为零时，输出也为空。两个分支的类型相同时结果沿用该类型。

浮点分支各自在被选中的位置接收梯度，广播轴上的贡献会累加。条件和离散坐标不参与求导。若只需给真值位置填一个常量，参见 [masked_fill](masked-fill.md)。

## 示例

先查找正数坐标，再把其余位置替换为零。对结果求和，只有原来的正数位置收到梯度。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[-2., 4., 0.], [3., -1., 5.]])
positive = x > 0
rows, cols = jt.where(positive)
assert str(rows.dtype) == str(cols.dtype) == "int64"
assert rows.tolist() == [0, 1, 1] and cols.tolist() == [1, 0, 2]
out = jt.where(positive, x, jt.zeros_like(x))
dx = jt.grad(out.sum(), x)
assert out.sync().location() == "cpu"
assert out.tolist() == [[0., 4., 0.], [3., 0., 5.]]
assert dx.tolist() == [[0., 1., 0.], [1., 0., 1.]]
```
