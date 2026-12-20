# jittor.Var.all

`jittor.Var.all(x, dim=(), keepdims=False, keepdim=None)`

<!-- implementation -->

检查每组中是否所有元素都为真。例如用 `(scores >= 0).all(-1)` 判断每个样本的全部分数是否非负。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 输入张量。调用 `x.all(...)` 时自动传入。 |
| `dim` | int、元组或列表 | `()` | 归约轴，可传负轴号。默认的空元组表示归约全部轴。 |
| `keepdims` | bool | `False` | 是否保留归约轴并把长度设为 1。 |
| `keepdim` | bool 或 None | `None` | 传入布尔值时优先于 `keepdims`。 |

## 返回值与真值规则

返回类型为 `bool` 的 `jt.Var`。例如输入为 `(B, T, C)`，沿 `dim=(1, 2)` 归约后得到 `(B,)`，保留轴后为 `(B, 1, 1)`。全局归约默认得到标量，可用 [item](var-item.md) 读取 Python 布尔值。

数值输入先按 `x != 0` 转成真值，因此负数和 NaN 都算真。空切片的结果为 `True`。只要组内有一个元素满足条件就算通过时，使用 [any](var-any.md)。

## 示例

每行有三项检查，只有第一行全部通过。保留末轴后，每行对应一个布尔值。

```python
import jittor as jt

jt.flags.use_cuda = 0
scores = jt.array([[0., 3., 1.], [4., -2., 1.]])
passed = (scores >= 0).all(dim=-1, keepdims=True)
assert passed.sync().location() == "cpu" and str(passed.dtype) == "bool"
assert tuple(passed.shape) == (2, 1)
assert passed.tolist() == [[True], [False]]
assert not passed.all().item()
print(passed.tolist())
```
