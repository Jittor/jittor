# jittor.gather

`jittor.gather(x, dim, index)`

<!-- implementation -->

沿指定轴按位置选值。每个输出位置都有自己的索引，因此同一批样本可以分别读取不同的类别得分。如果所有行都要选同一组列，用 [index_select](index-select.md) 更直接。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 输入数据。以形状 `(B, C)` 的得分表为例，行表示样本，列表示类别。 |
| `dim` | int | 必填 | 用索引替换坐标的轴。负轴号从末尾计数。 |
| `index` | jt.Var | 必填 | 整数索引张量，建议用 `int32` 或 `int64`。各索引值取 `[0, x.shape[dim])`。非空时维数须与 `x` 相同。 |

## 返回值与索引规则

返回形状与 `index` 相同、数据类型与 `x` 相同的 `jt.Var`。对于二维输入，`dim=1` 时 `out[i, j] = x[i, index[i, j]]`。`dim=0` 时 `out[i, j] = x[index[i, j], j]`。

非索引轴上，`index` 的长度不能大于输入对应长度，较短的轴只取前面对应的位置。索引张量不会自动广播到输入形状。若每个样本只有一个类别编号，请先将 `(B,)` 的标签通过 `labels.unsqueeze(1)` 变为 `(B, 1)`，选取后可用 `.squeeze(1)` 恢复向量。空索引返回同形状的空结果。

## 梯度与示例

浮点输入的梯度按索引加回原位置。重复选择会累加，未选择的位置为零。整数索引不参与求导。下面第一行选择两次类别 2，第二行选择类别 0 和 1。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1., 3., 5.], [2., 4., 6.]])
index = jt.array([[2, 2], [0, 1]], dtype="int32")
chosen = jt.gather(x, 1, index)
dx = jt.grad(chosen.sum(), x)
assert chosen.sync().location() == "cpu"
assert list(chosen.shape) == [2, 2]
assert chosen.tolist() == [[5., 5.], [2., 4.]]
assert dx.tolist() == [[0., 0., 2.], [1., 1., 0.]]
```
