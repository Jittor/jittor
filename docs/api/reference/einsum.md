# jittor.einsum

`jittor.einsum(equation, *operands)`

<!-- implementation -->

用轴标签描述张量的乘积、求和和重排。比如 `'btd,d->bt'` 表示保留批次 `b` 和时间 `t`，沿特征 `d` 做加权求和。若只是常规矩阵乘积，[matmul](matmul.md) 的写法更短。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `equation` | str 或 jt.Var | 必填 | 常用形式为下标字符串，逗号分隔各输入，`->` 右侧指定输出轴。交替传入张量和下标列表时，此位置放第一个张量。 |
| `*operands` | jt.Var、tuple 或 list | 依表达式而定 | 字符串形式可逐个传入张量，也可用一个列表或元组传入所有张量。需要至少一个输入张量。 |

## 返回值和下标规则

返回 `jt.Var`。显式输出中，保留的标签按写出的顺序排列，没有保留的轴求和。省略号 `...` 表示一组可广播的轴。建议显式写出输出，避免默认排序改变轴顺序。

| 表达式 | 输入形状 | 结果 |
|---|---|---|
| `'ij->ji'` | `(M, N)` | `(N, M)`，转置 |
| `'ii->i'` | `(N, N)` | `(N,)`，对角线 |
| `'ii->'` | `(N, N)` | 标量，矩阵的迹 |
| `'...ij,...jk->...ik'` | `(..., M, K)` 和 `(..., K, N)` | `(..., M, N)`，批量矩阵乘积 |

同一张量内重复的标签对应的轴必须等长。不同输入的相同标签允许长度为 1 的轴参与广播。另一种写法 `jt.einsum(x, [0, 1], w, [1], [0])` 等价于 `jt.einsum('ij,j->i', x, w)`，整数标签取 0 到 51。

## 梯度与示例

对所有时间步复用同一组权重。加权和再求总和时，权重梯度累加所有批次和时间步的对应特征。对角线表达式只给被选中的对角位置传递梯度。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[[1., 2.], [3., 4.]], [[5., 6.], [7., 8.]]])
w = jt.array([2., 1.])
scores = jt.einsum("btd,d->bt", x, w)
dw = jt.grad(scores.sum(), w)
assert scores.sync().location() == "cpu"
assert scores.tolist() == [[4., 10.], [16., 22.]]
assert dw.tolist() == [16., 20.]
assert jt.einsum("ii->i", scores).tolist() == [4., 22.]
```
