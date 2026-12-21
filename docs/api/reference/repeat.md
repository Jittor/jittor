# jittor.repeat

`jittor.repeat(x, *shape)`

<!-- implementation -->

把输入作为一整块，沿各轴重复铺开。例如把向量 `[1, 2]` 重复两次得到 `[1, 2, 1, 2]`。要得到 `[1, 1, 2, 2]`，使用 [repeat_interleave](repeat-interleave.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 要重复的张量。 |
| `*shape` | int、tuple 或 list | 各轴的重复次数 | 非负整数倍数，可以分开传入或放在一个元组或列表里。每个 1 表示保留该轴长度。 |

## 返回值与形状

返回重复后的 `jt.Var`。输入尺寸和重复次数从右对齐，较短的一方在左侧补 1。输出轴长度等于对齐后的输入长度乘以重复次数。

| 输入形状 | 重复次数 | 输出形状 |
|---|---|---|
| `(3,)` | `(2, 4)` | `(2, 12)` |
| `(2, 3)` | `(2,)` | `(2, 6)` |
| `(2, 3)` | `(3, 1)` | `(6, 3)` |

原生实现允许重复次数少于输入维数。输出元素数随所有倍数的乘积增长。如果只需沿单例轴复用数据，可以用 [expand](expand.md) 指定目标长度。梯度会从每个副本累加回对应的输入位置。

## 示例

把两个特征排成两行，每行包含三组。对全部输出求和时，每个原特征接收六份梯度。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([1., 2.])
tiled = jt.repeat(x, 2, 3)
dx = jt.grad(tiled.sum(), x)
assert tiled.sync().location() == "cpu" and list(tiled.shape) == [2, 6]
assert tiled.tolist() == [[1., 2., 1., 2., 1., 2.]] * 2
assert dx.tolist() == [6., 6.]
```
