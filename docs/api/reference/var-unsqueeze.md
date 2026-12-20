# jittor.Var.unsqueeze

`jittor.Var.unsqueeze(x, dim)`

<!-- implementation -->

在指定位置插入一个长度为 1 的轴。常见用法包括给一条样本添加批次轴，或把每个样本的权重从 `(N,)` 变成 `(N, 1)`，以便与 `(N, D)` 的特征逐行相乘。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 输入张量。调用 `x.unsqueeze(dim)` 时自动传入。 |
| `dim` | int | 必填 | 新轴在结果中的位置。若输入有 `D` 个轴，有效范围为 `[-D-1, D]`，两端都可以取。 |

## 返回值与广播

返回维数增加 1 的 `jt.Var`。`x.unsqueeze(0)` 在最前面插入新轴，`x.unsqueeze(-1)` 在末尾插入新轴。负轴号按结果维数解释。标量插入一个轴后变为长度为 1 的向量。轴越界会引发 `IndexError`。

插入轴保持元素总数和原有顺序，后续运算按广播规则匹配维度。例如两个长度为 3 的向量分别变成 `(3, 1)` 和 `(1, 3)` 后，相乘会得到 `(3, 3)` 的外积。若要删除插入的轴，可调用 [squeeze](var-squeeze.md) 并指定对应轴号。

## 示例

把每条样本的缩放系数变成列向量，使同一行的三个特征使用相同的系数。

```python
import jittor as jt

jt.flags.use_cuda = 0
features = jt.array([[1., 2., 3.], [4., 6., 8.]])
scale = jt.array([2., 0.5])
column = scale.unsqueeze(-1)
assert list(column.shape) == [2, 1]
scaled = (features * column).sync()
assert scaled.location() == "cpu"
assert scaled.tolist() == [[2., 4., 6.], [2., 3., 4.]]
assert column.squeeze(-1).tolist() == scale.tolist()
assert scale.unsqueeze(0).tolist() == [[2., 0.5]]
```
