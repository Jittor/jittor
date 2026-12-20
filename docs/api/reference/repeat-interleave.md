# jittor.repeat_interleave

`jittor.repeat_interleave(x, repeats=None, dim=None, output_size=None)`

<!-- implementation -->

沿一个轴逐项重复，每项的副本连续排列。比如将一组样本按各自的次数扩充，或根据每组的元素数生成组编号。整段平铺可用 [repeat](repeat.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 提供 `repeats` 时为原始数据。省略 `repeats` 时必须是一维 `int32` 或 `int64` 计数张量。 |
| `repeats` | int、整数序列、整数 jt.Var 或 None | `None` | 一个次数供所有位置共用，或为所选轴的每个位置给出一个非负次数。`None` 选择生成组编号的用法。 |
| `dim` | int 或 None | `None` | 数据模式下省略时先展平。指定轴则整片重复，允许负轴号。生成组编号时须为 `None`。 |
| `output_size` | int 或 None | `None` | 重复后的轴长度，应等于所有位置的重复次数之和。省略时由次数计算。 |

## 返回值和边界

返回 `jt.Var`。给定 `dim` 时其他轴不变。对于长度为 `L` 的轴和统一次数 `r`，输出轴长为 `L * r`。逐项次数为零的位置会跳过。省略 `dim` 后的输出为一维。

只传计数张量 `counts` 时，返回与计数同类型的一维索引，编号 `i` 连续出现 `counts[i]` 次。例如 `[2, 0, 1]` 得到 `[0, 0, 2]`。计数为负或 `output_size` 与所需长度不符会导致错误。按张量次数推断长度可能需要同步。

## 梯度与示例

每一行的梯度是对应输出行梯度的总和。未选中的行梯度为零。离散重复次数不参与求导。下面用同一组次数生成重复样本和对应的原行号。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1., 2.], [3., 4.], [5., 6.]])
counts = jt.array([2, 0, 1], dtype="int32")
rows = jt.repeat_interleave(x, counts, dim=0, output_size=3)
dx = jt.grad(rows.sum(), x)
assert rows.sync().location() == "cpu"
assert rows.tolist() == [[1., 2.], [1., 2.], [5., 6.]]
assert jt.repeat_interleave(counts).tolist() == [0, 0, 2]
assert dx.tolist() == [[2., 2.], [0., 0.], [1., 1.]]
```
