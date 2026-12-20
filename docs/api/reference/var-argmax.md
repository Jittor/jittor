# jittor.Var.argmax

`jittor.Var.argmax(x: jittor.jittor_core.Var, dim: int, keepdims: bool = False, keepdim=None)`

<!-- implementation -->

同时取得最大元素的下标和分数。分类任务中若每行存放一个样本的类别分数，可沿最后一轴直接选择类别。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 输入张量。调用 `x.argmax(...)` 时自动传入。 |
| `dim` | int 或 None | 必填 | 指定一个比较轴。负轴号从末尾开始计数。显式传入 `None` 时先展平。 |
| `keepdims` | bool | `False` | 是否让两个结果都保留长度为 1 的归约轴。 |
| `keepdim` | bool 或 None | `None` | 非空时覆盖 `keepdims`，建议只使用一种拼写。 |

## 返回值与下标

按 `indices, values = x.argmax(dim)` 解包。第一项是从零开始的 `int32` 下标，第二项是对应的最大值，类型与输入相同。两个张量形状一致。对形状为 `(B, C)` 的输入沿末轴归约，默认得到 `(B,)`，保留轴后为 `(B, 1)`。

下标沿指定轴计数。CPU 上遇到多个相等的有限最大值时选第一个。指定的轴越界或该轴长度为 0 时抛出 `IndexError`。只关心数值时可用 [max](var-max.md)。

`x.argmax(None)` 返回展平后的位置和对应值。此时默认两项都是标量，`keepdims=True` 时均为 `(1,)`，原输入的各轴已被合并。

## 示例

第一行的最高分并列，第二行含有整批最高分。比较行内类别下标和全局展平下标。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[5., 5., 2.], [1., 9., 3.]])
labels, scores = x.argmax(-1, keepdims=True)
assert labels.sync().location() == "cpu" and str(labels.dtype) == "int32"
assert tuple(labels.shape) == tuple(scores.shape) == (2, 1)
assert labels.tolist() == [[0], [1]] and scores.tolist() == [[5.], [9.]]
index, value = x.argmax(None)
assert tuple(index.shape) == tuple(value.shape) == ()
assert index.item() == 4 and value.item() == 9.
print(labels.tolist(), index.item())
```
