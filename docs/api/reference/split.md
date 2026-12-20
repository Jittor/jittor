# jittor.split

`jittor.split(d, split_size, dim=0)`

<!-- implementation -->

沿一个轴顺序取出连续片段。已知每块的长度时传一个整数。若几组特征宽度不同，可列出各段的长度。只知道期望的分块数量时，参见 [chunk](chunk.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `d` | jt.Var | 必填 | 要拆分的张量，至少有一个轴。 |
| `split_size` | int、list 或 tuple | 必填 | 整数表示每块的目标长度。整数序列为各块的非负长度，其总和必须等于拆分轴长度。 |
| `dim` | int | `0` | 拆分的轴。`0` 常用于批次，`-1` 表示最后一轴。 |

## 返回值与边界

返回由 `jt.Var` 组成的元组。各段保持原维数和其他轴长度，按原先顺序排列。沿相同轴用 [concat](concat.md) 可以还原原张量。各段可能共享输入存储，要独立修改时请先复制。

- 将长度 7 按 `split_size=3` 拆分得到长度 `3, 3, 1`。尾段不会自动填充。
- 显式指定 `[2, 0, 5]` 会保留中间的空段。长度之和不匹配时会引发 `ValueError`。
- 用非负整数拆分长度为 0 的轴，返回一个空段。非空轴要求正的整数块长。轴越界会引发 `ValueError`。

## 梯度与示例

反向传播将各段的梯度放回对应位置。下面分别给前两列和末列乘以不同系数，未使用的中间列对损失没有贡献。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1., 2., 3., 4.], [5., 6., 7., 8.]])
first, middle, last = jt.split(x, [2, 1, 1], dim=-1)
dx = jt.grad(first.sum() * 2 + last.sum() * 3, x)
assert first.sync().location() == "cpu"
assert first.tolist() == [[1., 2.], [5., 6.]]
assert middle.tolist() == [[3.], [7.]]
assert last.tolist() == [[4.], [8.]]
assert dx.tolist() == [[2., 2., 0., 3.], [2., 2., 0., 3.]]
assert [p.shape[1] for p in jt.split(x, 3, dim=1)] == [3, 1]
```
