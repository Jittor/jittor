# jittor.amax

`jittor.amax(input, dim=None, keepdim=False, keepdims=None)`

<!-- implementation -->

在一组轴上找出最大值。对于多通道图像特征，可沿高和宽两轴同时计算每张特征图的峰值，并保留这两轴以便逐通道缩放。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | jt.Var | 必填 | 实数输入张量。要比较绝对值大小时，请先取 `jt.abs(input)`。 |
| `dim` | int、tuple、list 或 None | `None` | 默认对所有元素取最大值。多个轴放在同一个序列中，例如 `(-2, -1)`。 |
| `keepdim` | bool | `False` | 设为 `True` 时将归约轴保留为长度 1。 |
| `keepdims` | bool 或 None | `None` | 显式传入非 `None` 值时覆盖 `keepdim`。 |

## 返回值、下标与梯度

返回只包含最大值的 `jt.Var`。对 `(N, C, H, W)` 的输入，指定 `dim=(-2, -1)` 得到 `(N, C)`，保留维度时为 `(N, C, 1, 1)`。若不传轴且保留维度，结果为 `(1, 1, 1, 1)`。选中长度为 0 的轴时会报错。

原生 [max](max.md) 和 `amax` 使用相同的极值计算。多轴同时归约时，每组所有并列峰值平分该组梯度。若依次归约不同轴，并列项的分组方式可能改变梯度分配。需要位置时，可将空间轴合并后用 `jt.argmax(x.flatten(2), -1)` 获取展平下标和峰值，详见 [argmax](argmax.md)。

## 示例

两张特征图各有四个元素。以每张图的最大绝对值为分母进行缩放。给分母设置正下限，避免全零特征图除以零。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[[[-4., 2.], [1., 0.]], [[0., 0.], [0., 0.]]]])
scale = jt.amax(jt.abs(x), dim=(-2, -1), keepdims=True).sync()
assert scale.location() == "cpu" and list(scale.shape) == [1, 2, 1, 1]
assert scale.tolist() == [[[[4.]], [[0.]]]]
scaled = x / jt.maximum(scale, 1e-6)
assert scaled.tolist() == [[[[-1., 0.5], [0.25, 0.]], [[0., 0.], [0., 0.]]]]
assert jt.amax(x, dim=(2, 3)).tolist() == [[2., 0.]]
```
