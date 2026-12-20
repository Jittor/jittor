# jittor.ones

`jittor.ones(*shape, dtype='float32')`

<!-- implementation -->

创建指定形状的全一张量。可用它给每个特征设置初始缩放系数，也可给每行数据追加一个常数特征。布尔类型的全一张量可用作初始全部有效的掩码。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*shape` | int、整数序列或张量形状 | 空元组 | 可写成多个位置参数 `2, 3`，也可将 `(2, 3)`、`[2, 3]` 或 `x.shape` 作为一个参数。 |
| `dtype` | str 或 Jittor 类型转换函数 | `'float32'` | 输出类型。用 `dtype='int32'` 得到整数 1，用 `dtype='bool'` 得到 `True`。 |

## 返回值与使用边界

返回新的 `jt.Var`。`jt.ones(())` 得到标量，`jt.ones(1)` 得到长度为 1 的向量，`jt.ones(2, 0)` 得到空矩阵。负维度引发 `RuntimeError`。原生实现也接受形状后紧跟类型的写法，如 `jt.ones(3, 'int32')`。

- `jt.ones(3, 3)` 的九个位置全为 1。若需要对角线为 1、其余为 0 的单位矩阵，可用 `jt.init.eye((3, 3))`。
- `jt.ones(x.shape)` 默认类型仍为 `float32`。若需同时沿用 `x` 的形状和类型，使用 [ones_like](ones-like.md)。

## 示例

为两条二维特征追加常数列。在第 1 轴拼接时，常数列需要形状 `(2, 1)`，这样才能和原矩阵保持相同的维数。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[2., 3.], [4., 5.]])
column = jt.ones(x.shape[0], 1).sync()
assert column.location() == "cpu"
assert list(column.shape) == [2, 1]
augmented = jt.concat([x, column], dim=1)
assert augmented.tolist() == [[2., 3., 1.], [4., 5., 1.]]
mask = jt.ones((2,), dtype="bool")
assert str(mask.dtype) == "bool" and mask.tolist() == [True, True]
```
