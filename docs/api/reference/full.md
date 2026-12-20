# jittor.full

`jittor.full(shape, val, dtype='float32')`

<!-- implementation -->

创建所有位置都等于指定常数的张量。例如，用 `-100` 填充尚未标注的类别编号，或用 `0.5` 初始化每个样本的权重。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `shape` | int、整数序列或张量形状 | 必填 | 一个整数表示向量长度。多维形状应合成一个参数，例如 `(2, 3)` 或 `[2, 3]`。 |
| `val` | 数值或 bool | 必填 | 所有元素共用的标量值。可按名称传入 `val=...`。 |
| `dtype` | str 或 Jittor 类型转换函数 | `'float32'` | 输出数据类型。可作为第三个位置参数，或用 `dtype=...` 指定。 |

## 返回值和类型转换

返回形状为 `shape` 的新 `jt.Var`。`jt.full(3, 2)` 返回三个值均为 `2.0` 的一维张量。创建两行三列的矩阵时写成 `jt.full((2, 3), val)`。`shape=()` 表示标量，含零的形状表示空张量，负维度引发 `RuntimeError`。

即使 `val` 是整数，默认结果仍为 `float32`。需要类别编号时显式指定整数类型。用 `'int32'` 填充有限且在范围内的小数时，小数部分向零截断。若每个位置需要不同的值，请用 [array](array.md)。要沿用已有张量的形状和类型，请用 [full_like](full-like.md)。

## 示例

给两条各有三个位置的序列建立填充标签矩阵。检查默认浮点类型和指定的整数类型，并给每个位置设置统一的初始权重。

```python
import jittor as jt

jt.flags.use_cuda = 0
default = jt.full(3, -100)
assert str(default.dtype) == "float32" and default.tolist() == [-100.] * 3
labels = jt.full((2, 3), val=-100, dtype="int32").sync()
assert labels.location() == "cpu"
assert str(labels.dtype) == "int32"
assert labels.tolist() == [[-100, -100, -100], [-100, -100, -100]]
weights = jt.full(labels.shape, 0.5)
assert weights.sum().item() == 3.
```
