# jittor.Var.any

`jittor.Var.any(x, dim=(), keepdims=False, keepdim=None)`

<!-- implementation -->

检查每组中是否至少有一个元素为真。例如对有效位置掩码沿时间轴归约，可以找出仍有有效词元的序列。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 输入张量。调用 `x.any(...)` 时自动传入。 |
| `dim` | int、元组或列表 | `()` | 归约轴，可传负轴号。默认的空元组表示归约全部轴。 |
| `keepdims` | bool | `False` | 是否保留归约轴并把长度设为 1。 |
| `keepdim` | bool 或 None | `None` | 传入布尔值时优先于 `keepdims`。 |

## 返回值与真值规则

返回类型为 `bool` 的 `jt.Var`。例如输入为 `(B, T, C)`，沿 `dim=(1, 2)` 归约后得到 `(B,)`，保留轴后为 `(B, 1, 1)`。全局归约默认得到标量，可用 [item](var-item.md) 读取 Python 布尔值。

数值输入先按 `x != 0` 转成真值，因此负数和 NaN 都算真。空切片的结果为 `False`。需要每个元素都满足条件时，使用 [all](var-all.md)。

## 示例

一个零表示该位置无效，非零表示有效。第一条序列全为零，其余两条都有可用位置。

```python
import jittor as jt

jt.flags.use_cuda = 0
mask = jt.array([[0, 0], [0, 2], [-1, 0]])
active = mask.any(dim=1)
assert active.sync().location() == "cpu" and str(active.dtype) == "bool"
assert tuple(active.shape) == (3,)
assert active.tolist() == [False, True, True]
assert active.any().item()
print(active.tolist())
```
