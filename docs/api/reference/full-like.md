# jittor.full_like

`jittor.full_like(x, val, dtype=None) -> jittor.jittor_core.Var`

<!-- implementation -->

照着已有张量的形状创建常数张量。适合为长短不同的批次建立填充值或权重，批量大小和序列长度均由输入决定。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 提供形状和默认数据类型的参考张量。 |
| `val` | 数值或 bool | 必填 | 填充每个位置的标量，会转换成结果的数据类型。 |
| `dtype` | str、Jittor 类型转换函数或 None | `None` | 默认沿用 `x.dtype`，指定类型后仅改变新张量的类型。 |

## 返回值与边界

返回新的 `jt.Var`，形状与 `x` 完全相同。标量仍为标量，空轴也会保留。函数按参考张量的设备信息创建结果，原生签名不接受 `device`。参考张量原值保持不变，新张量的数值也不依赖这些原值。

- 参考张量是 `int32` 时，`jt.full_like(x, 0.5)` 会把每个位置填成整数 0。要保留小数，请显式指定 `dtype='float32'`。
- 若给布尔掩码填充非零数，结果是 `True`。要把掩码形状用于整数标签，请显式指定整数类型。
- 如需自行决定形状，可用 [full](full.md)。它的默认类型为 `float32`。

## 示例

给每个整数编号建立一个初始权重。第一种写法沿用整数类型，第二种显式指定浮点数并保留 `0.5`。

```python
import jittor as jt

jt.flags.use_cuda = 0
ids = jt.array([[5, 3], [2, 8]], dtype="int32")
inherited = jt.full_like(ids, 0.5)
assert str(inherited.dtype) == "int32"
assert inherited.tolist() == [[0, 0], [0, 0]]
weights = jt.full_like(ids, 0.5, dtype="float32").sync()
assert weights.location() == "cpu" and str(weights.dtype) == "float32"
assert weights.tolist() == [[0.5, 0.5], [0.5, 0.5]]
assert ids.tolist() == [[5, 3], [2, 8]]
```
