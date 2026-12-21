# jittor.zeros_like

`jittor.zeros_like(x, dtype=None) -> jittor.jittor_core.Var`

<!-- implementation -->

按参考张量的形状创建全零张量。常用于给动态批次配套创建累计值，或在条件选择中将无效位置替换为零。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 参考张量。沿用所有轴的长度，包括长度为 1 或 0 的轴。 |
| `dtype` | str、Jittor 类型转换函数或 None | `None` | 省略时沿用 `x.dtype`，可显式指定 `'float32'`、`'int32'` 或 `'bool'` 等类型。 |

## 返回值与使用边界

返回新的 `jt.Var`，与参考张量同形状。函数在参考张量的设备上下文中调用 [zeros](zeros.md)，原生接口不接受 `device` 参数。若只传 `x.shape` 给 `jt.zeros`，则使用后者默认的 `float32` 类型。

`zeros_like` 不读取参考张量的元素值。即使某个输入元素是无穷大，该位置也会直接生成零。用 `x * 0` 时，无穷大乘零可能产生 `NaN`。调用此函数会保留 `x` 原值，也不会清空优化器已累积的梯度。

## 示例

整数读数中 `-1` 表示缺测。生成一个同形状的零张量，再用 `jt.ternary` 替换缺测项。另建浮点型累计值以便后续计算。

```python
import jittor as jt

jt.flags.use_cuda = 0
readings = jt.array([[3, -1], [-1, 5]], dtype="int32")
zeros = jt.zeros_like(readings).sync()
assert zeros.location() == "cpu" and str(zeros.dtype) == "int32"
clean = jt.ternary(readings >= 0, readings, zeros)
assert clean.tolist() == [[3, 0], [0, 5]]
assert readings.tolist() == [[3, -1], [-1, 5]]
total = jt.zeros_like(readings, dtype="float32")
assert str(total.dtype) == "float32" and total.sum().item() == 0.
```
