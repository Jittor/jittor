# jittor.all

`jittor.all(x, dim=(), keepdims=False, keepdim=None)`

<!-- implementation -->

检查一组元素是否全部为真。常用于验证一条样本的每个字段是否都满足约束。只要一项成立就可以时，使用 [any](any.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 布尔或数值张量。数值通过 `x != 0` 判定真值，负数和 `NaN` 都算真。 |
| `dim` | int、tuple 或 list | `()` | 沿一个或多个轴检查。默认空元组表示检查全部元素。支持负轴号。 |
| `keepdims` | bool | `False` | 设为 `True` 后，被检查的轴长度变为 1，便于广播。 |
| `keepdim` | bool 或 None | `None` | 非 `None` 时覆盖 `keepdims`。 |

## 返回值和边界

返回布尔类型的 `jt.Var`。对形状 `(B, T, D)` 的输入，`dim=-1` 得到 `(B, T)`，`dim=(1, 2)` 得到 `(B,)`。省略轴时得到标量张量，可通过 `.item()` 读取单个布尔值。

- 只要有一项为假，该组就返回 `False`。空组的逻辑与为 `True`。若还要求组内有样本，请另行检查长度。
- 要验证数据全部有限，请使用 `jt.all(jt.isfinite(x))`。直接对数值调用 `all` 只能检查是否全部非零。
- 原生 `dim=()` 表示全部轴。[torch.all](torch-all.md) 兼容接口显式传 `dim=()` 时保留原形状。逻辑结果不参与求导。

## 示例

检查每行的分数是否都在闭区间 0 到 1 之内。保留末轴后，整行标志可以直接广播到得分表上。

```python
import jittor as jt

jt.flags.use_cuda = 0
scores = jt.array([[0., 0.5, 1.], [0.2, 1.5, 0.3]])
valid = (scores >= 0.) & (scores <= 1.)
rows = jt.all(valid, dim=-1, keepdims=True).sync()
assert rows.location() == "cpu" and list(rows.shape) == [2, 1]
assert str(rows.dtype) == "bool" and rows.tolist() == [[True], [False]]
assert not jt.all(valid).item()
filtered = jt.where(rows, scores, jt.zeros_like(scores))
assert filtered.tolist() == [[0., 0.5, 1.], [0., 0., 0.]]
```
