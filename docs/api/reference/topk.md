# jittor.topk

`jittor.topk(input, k, dim=None, largest=True, sorted=True)`

<!-- implementation -->

沿指定轴取出最大的或最小的 `k` 个值，同时取得它们在原轴上的位置。用在分类任务中时，第一项给出候选得分，第二项给出类别编号。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | jt.Var | 必填 | 待选择的张量，例如形状为 `(B, C)` 的类别得分。 |
| `k` | int | 必填 | 每组选择的元素数。通常取 0 到所选轴的长度，布尔值和小数会引发 `TypeError`。 |
| `dim` | int 或 None | `None` | 默认沿最后一轴选择。可用负数从末尾计数。 |
| `largest` | bool | `True` | 默认选最大的值，设为 `False` 选最小的值。 |
| `sorted` | bool | `True` | 默认按从大到小或从小到大排列所选值。`False` 时仍可能有序，当前原生 CPU 路径仍排序。 |

## 返回值与边界

返回 `(values, indices)`。值沿用输入类型，索引为从 0 开始的 `int64` 张量。对非标量输入，一般只将 `dim` 轴的长度换成 `k`，其他轴不变。`k=1` 时保留长度为 1 的轴。不同位置的数值相等时，不要依赖固定的并列顺序。

- 对普通非标量张量，`k=0` 得到两个空张量。形状 `(0, 4)` 沿末轴取 2 项得到 `(0, 2)`。超出所选轴长度的 `k` 会引发 `RuntimeError`，但原生接口对一维空向量保留例外，`k=1` 仍返回两个空向量。
- 对标量，`k=0` 和 `k=1` 都返回标量值和标量索引 0，`dim` 可省略或取 `0`、`-1`。负 `k` 和大于 1 的 `k` 均无效。
- 浮点值的梯度传回被选中的输入位置。未选中的位置得到零梯度，整数索引不参与求导。并列值在选择边界处可能使梯度依赖实际选中的索引。

## 示例

每行选择两个最高分。用 [gather](gather.md) 根据返回的列号重新取值，检查值与索引的对应关系，再对选中值的总和求导。

```python
import jittor as jt

jt.flags.use_cuda = 0
scores = jt.array([[1., 7., 4.], [5., 2., 9.]])
values, indices = jt.topk(scores, 2, dim=1)
ds = jt.grad(values.sum(), scores)
assert values.sync().location() == "cpu" and str(indices.dtype) == "int64"
assert values.tolist() == [[7., 4.], [9., 5.]]
assert indices.tolist() == [[1, 2], [2, 0]]
assert jt.gather(scores, 1, indices).tolist() == values.tolist()
assert ds.tolist() == [[0., 1., 1.], [1., 0., 1.]]
empty, ids = jt.topk(scores, 0)
assert list(empty.shape) == list(ids.shape) == [2, 0]
```
