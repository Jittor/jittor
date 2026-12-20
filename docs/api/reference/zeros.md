# jittor.zeros

`jittor.zeros(*shape, dtype='float32')`

<!-- implementation -->

创建指定形状的全零张量，常用于初始化累计值、偏置和填充区域。`jt.zeros(2, 3)` 和 `jt.zeros((2, 3))` 都会产生两行三列的矩阵。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*shape` | int、整数序列或张量形状 | 空元组 | 各维长度作为位置参数分开传入，或传入一个元组、列表或 `x.shape`。每维都应为非负整数。 |
| `dtype` | str 或 Jittor 类型转换函数 | `'float32'` | 输出类型，例如 `'int32'`、`'bool'` 或 `jt.float64`。布尔类型的零表示 `False`。 |

## 返回值与形状

返回新的 `jt.Var`。形状参数表示每个轴的长度。要把一组数值本身放进张量，请用 [array](array.md)。

| 调用 | 形状 | 元素数 |
|---|---|---|
| `jt.zeros(())` | `()`，标量 | 1 |
| `jt.zeros(1)` | `(1,)`，向量 | 1 |
| `jt.zeros(0, 3)` | `(0, 3)`，空矩阵 | 0 |

负维度引发 `RuntimeError`，这里不能用 `-1` 推断长度。形状按位置传入，类型建议写成 `dtype='int32'`。原生接口也识别末尾的类型参数，例如 `jt.zeros((2, 3), 'int32')`。

## 示例

每列累计两次观测值。`jt.zeros(x.shape)` 只取形状，默认用浮点数。如果还要沿用参考张量的整数类型，使用 [zeros_like](zeros-like.md)。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([1, 4, 2], dtype="int32")
total = jt.zeros(x.shape).sync()
assert total.location() == "cpu" and str(total.dtype) == "float32"
assert total.tolist() == [0., 0., 0.]
total = total + x + jt.array([2, 1, 3])
assert total.tolist() == [3., 5., 5.]
scalar = jt.zeros(())
assert list(scalar.shape) == [] and scalar.item() == 0.
empty = jt.zeros(0, 3)
assert list(empty.shape) == [0, 3] and empty.numel() == 0
```
