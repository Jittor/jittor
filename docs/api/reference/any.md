# jittor.any

`jittor.any(x, dim=(), keepdims=False, keepdim=None)`

<!-- implementation -->

判断每组是否至少有一个元素为真。例如从逐位置的异常标志生成逐样本的异常标志。每个位置都必须满足条件时，使用 [all](all.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 布尔或数值张量。零为假，其他数值为真，包括负数和 `NaN`。 |
| `dim` | int、tuple 或 list | `()` | 需要归约的轴。默认对全部元素判断。负轴号从末尾开始计数。 |
| `keepdims` | bool | `False` | 默认删除归约轴。设为 `True` 时保留这些轴，长度为 1。 |
| `keepdim` | bool 或 None | `None` | 传入非 `None` 的值时覆盖 `keepdims`。 |

## 返回值与边界

返回布尔类型 `jt.Var`。形状为 `(B, T)` 的输入沿轴 1 判断时，结果形状为 `(B,)`。设置 `keepdim=True` 后得到 `(B, 1)`。整个组为假或没有元素时，返回 `False`。布尔判断不会向输入传递梯度。

省略轴或传入 `dim=()` 都会得到全局判断。[torch.any](torch-any.md) 兼容接口显式传入空元组时只做逐项真值转换。若需得知哪些样本满足条件，可把归约结果传给 [where](where.md) 查找坐标。若要统计次数，可对布尔条件使用 [sum](sum.md)。

## 示例

把负数视为缺失记录。第一行无缺失，第二和第三行至少有一个缺失位置。分别取得行标志、行编号以及整个表的判断。

```python
import jittor as jt

jt.flags.use_cuda = 0
data = jt.array([[0, 2], [-1, 3], [4, -1]])
missing = data < 0
flags = jt.any(missing, dim=1).sync()
assert flags.location() == "cpu" and list(flags.shape) == [3]
assert flags.tolist() == [False, True, True]
ids, = jt.where(flags)
assert ids.tolist() == [1, 2]
assert jt.any(missing).item()
assert list(jt.any(missing, dim=1, keepdim=True).shape) == [3, 1]
```
