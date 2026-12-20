# jittor.Var.mean

`jittor.Var.mean(x, *args, **kwargs)`

<!-- implementation -->

计算指定轴上的算术平均值。对形状为 `(N, C, H, W)` 的图像特征，沿高度和宽度归约可为每个样本的每个通道得到一个平均值。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 输入张量。调用 `x.mean(...)` 时自动传入。 |
| `*args` | 轴编号或轴序列，可选布尔值 | 无 | 依次指定归约轴和是否保留这些轴。省略轴时对全部元素取平均。 |
| `**kwargs` | 关键字参数 | 无 | 可用 `dim` 指定一个轴，或用 `dims` 指定多个轴。`keepdims` 默认为 `False`。 |

## 返回值与分母

返回 `jt.Var`，每个结果等于对应元素的和除以参与计算的元素数。对布尔输入，结果是为真的元素比例。空切片没有可用的平均值，浮点结果为 NaN。

`x.mean()` 默认得到形状为 `()` 的标量。对四维输入调用 `x.mean(dims=(2, 3))` 得到 `(N, C)`，保留轴后得到 `(N, C, 1, 1)`。补零位置也会计入分母。若只想平均有效位置，可用 [sum](var-sum.md) 分别求有效值总和与有效位置数，并单独处理计数为零的样本。

## 示例

分别求两个通道的空间平均值，再通过广播减去各自的均值。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[[[1., 3.], [5., 7.]], [[2., 4.], [6., 8.]]]])
means = x.mean(dims=(2, 3), keepdims=True)
centered = x - means
assert means.sync().location() == "cpu"
assert tuple(means.shape) == (1, 2, 1, 1)
assert means.tolist() == [[[[4.]], [[5.]]]]
assert centered.mean(dims=(2, 3)).tolist() == [[0., 0.]]
assert x.mean().item() == 4.5
print(means.tolist())
```
