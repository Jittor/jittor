# jittor.masked_fill

`jittor.masked_fill(x, mask, value)`

<!-- implementation -->

将掩码为真的位置替换为同一个值，保留其他位置。常用于把填充词元的特征清零，或给无效观测设置统一的缺省值。也可写成 `x.masked_fill(mask, value)`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 原始数据张量。 |
| `mask` | jt.Var | 必填 | 布尔掩码。`True` 表示替换，`False` 表示保留。形状应与输入相同或能广播到输入形状。 |
| `value` | 数值、bool 或标量 jt.Var | 必填 | 填入真值位置的常数。建议使用与输入类型兼容且能表示的值。 |

## 返回值与形状

返回新的 `jt.Var`，原输入保持不变。若掩码能广播到输入且填充值为标量，结果形状与输入相同。输入有空轴时，使用相同形状的掩码仍得到空张量。混合不同类型时可能发生类型转换，需要固定输出类型时请先对齐数据和填充值的类型。

掩码按最右轴对齐。对于形状 `(B, T, D)` 的特征和 `(B, T)` 的填充标志，使用 `mask.unsqueeze(-1)` 得到 `(B, T, 1)`，再对每个填充位置的全部特征进行替换。直接传入 `mask` 可能对齐到错误的轴。如果手上是需要保留的位置，请先反转掩码。需要在两组数据之间逐项选择时，使用 [where](where.md)。

## 梯度与示例

固定填充值时，未被替换的位置将上游梯度传给浮点输入，被替换的位置梯度为零。掩码不参与求导。下面每个词元有两个特征，用一个标志同时屏蔽两项。清零后做均值仍会计入这些位置，若想只平均有效词元，需按有效数量单独计算分母。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[[1., 2.], [3., 4.], [5., 6.]]])
padding = jt.array([[False, True, False]])
out = jt.masked_fill(x, padding.unsqueeze(-1), 0.)
dx = jt.grad(out.sum(), x)
assert out.sync().location() == "cpu" and list(out.shape) == [1, 3, 2]
assert out.tolist() == [[[1., 2.], [0., 0.], [5., 6.]]]
assert dx.tolist() == [[[1., 1.], [0., 0.], [1., 1.]]]
assert x.tolist()[0][1] == [3., 4.]
```
