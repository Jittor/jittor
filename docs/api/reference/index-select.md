# jittor.index_select

`jittor.index_select(input: jittor.jittor_core.Var, dim: int, indices: jittor.jittor_core.Var) -> jittor.jittor_core.Var`

<!-- implementation -->

沿一个轴按同一组编号选取完整切片。可用它重新排列批次中的样本，或为每个样本选取相同的特征列。输出按编号给出的顺序排列，允许重复选择。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | jt.Var | 必填 | 源张量，至少有一个轴。 |
| `dim` | int | 必填 | 选择的轴。`0` 选第一轴上的切片，`-1` 选最后一轴。 |
| `indices` | jt.Var | 必填 | 一维整数索引向量，建议用 `int32` 或 `int64`。各值取 `[0, input.shape[dim])`。 |

## 返回值与形状

返回与输入同类型、同维数的 `jt.Var`。第 `dim` 轴的长度变为 `indices.shape[0]`，其他轴长度不变。例如 `(B, T, D)` 的输入按轴 1 选择 `K` 个时间步后得到 `(B, K, D)`，所有样本都取这 `K` 个时间步。

只选一个位置时也要传长度为 1 的向量，如 `jt.array([2])`，相应轴仍保留。Python 列表会引发 `TypeError`，标量或二维索引会引发 `IndexError`。若要让各行选取不同列，使用与输入同维数的索引配合 [gather](gather.md)。

## 梯度与示例

每个被选中的切片收到对应的输出梯度，同一切片的多次贡献会累加。索引本身不参与求导。下面两行都按 `2, 0, 2` 选择列，因而最后一列收到两份梯度。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1., 3., 5.], [2., 4., 6.]])
indices = jt.array([2, 0, 2], dtype="int32")
selected = jt.index_select(x, -1, indices)
dx = jt.grad(selected.sum(), x)
assert selected.sync().location() == "cpu"
assert selected.tolist() == [[5., 1., 5.], [6., 2., 6.]]
assert dx.tolist() == [[1., 0., 2.], [1., 0., 2.]]
one = jt.index_select(x, 0, jt.array([1]))
assert list(one.shape) == [1, 3] and one.tolist() == [[2., 4., 6.]]
```
