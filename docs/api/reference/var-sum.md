# jittor.Var.sum

`jittor.Var.sum(x, *args, **kwargs)`

<!-- implementation -->

把指定轴上的元素相加。对形状为 `(B, T)` 的逐位置损失，`x.sum(1)` 给出每个样本的总损失，`x.sum()` 给出整批总损失。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 输入张量。调用 `x.sum(...)` 时自动传入。 |
| `*args` | 轴编号或轴序列，可选布尔值 | 无 | 第一个位置参数指定要归约的轴，第二个指定是否保留这些轴。省略轴时对全部元素求和。 |
| `**kwargs` | 关键字参数 | 无 | 用 `dim` 指定单轴，或用 `dims` 指定多个轴。`keepdims` 默认为 `False`。 |

## 返回值与形状

返回 `jt.Var`。默认移除被归约的轴，其余轴的相对顺序不变。设置 `keepdims=True` 后，归约轴的长度变成 1，结果可直接与输入广播。全部归约得到形状为 `()` 的标量，可用 [item](var-item.md) 读取。

对布尔张量求和可统计为真的元素数。空切片的和为 0。需要每组的算术平均值时可用 [mean](var-mean.md)。

## 示例

按行统计有效位置数。保留末轴后，计数形状为 `(2, 1)`。两个样本合计有三个有效位置。

```python
import jittor as jt

jt.flags.use_cuda = 0
valid = jt.array([[True, False, True], [False, True, False]])
counts = valid.sum(dim=1, keepdims=True)
total = valid.sum()
assert counts.sync().location() == "cpu"
assert tuple(counts.shape) == (2, 1) and counts.tolist() == [[2], [1]]
assert tuple(total.shape) == () and total.item() == 3
print(counts.tolist(), total.item())
```
