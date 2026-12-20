# jittor.expand

`jittor.expand(x, *shape)`

<!-- implementation -->

沿长度为 1 的轴广播数据。例如让一行偏置在多条样本间复用。`shape` 指定最终各轴的长度。若需要把已有的多元素序列整体重复，请用 [repeat](repeat.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 输入张量，现有轴与目标形状从右向左对齐。 |
| `*shape` | int、tuple 或 list | 目标形状 | 分开传入各维长度，或传入一个完整形状。与已有轴对应的位置可用 `-1` 保持原长度。 |

## 返回值与限制

返回广播后的 `jt.Var`。目标维数应至少等于输入维数。可以在左边补新轴并写出其长度，也可扩展已有的单例轴。原来长度大于 1 的轴应保持原长度。`-1` 表示沿用对应轴的长度，不能用它推断新轴。

例如 `(2, 1)` 经 `jt.expand(x, -1, 3)` 得到 `(2, 3)`，而长度为 3 的向量可用 `jt.expand(x, 2, -1)` 得到两行。若重复方向不对，请先用 [unsqueeze](var-unsqueeze.md) 明确插入轴的位置。

扩展结果按视图处理，多个逻辑位置可能对应同一个存储位置。需要逐项写入时先调用 `.clone()`。反向传播会沿扩展轴对各位置的梯度求和。

## 示例

两条样本共用一行偏置。对每个位置加权后求和，偏置梯度是两行权重的逐列和。

```python
import jittor as jt

jt.flags.use_cuda = 0
bias = jt.array([[1., 2., 3.]])
rows = jt.expand(bias, 2, -1)
weights = jt.array([[1., 2., 3.], [4., 5., 6.]])
db = jt.grad((rows * weights).sum(), bias)
assert rows.sync().location() == "cpu"
assert rows.tolist() == [[1., 2., 3.], [1., 2., 3.]]
assert db.tolist() == [[5., 7., 9.]]
```
