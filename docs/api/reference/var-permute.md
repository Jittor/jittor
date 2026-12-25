# jittor.Var.permute

`jittor.Var.permute(x, *dim)`

<!-- implementation -->

按给出的次序重排轴。用 `x.permute((2, 0, 1))` 可把一张图片从 `(高度, 宽度, 通道)` 转换为 `(通道, 高度, 宽度)`。元组中依次写出各输出轴所对应的原轴号。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 原始张量。调用 `x.permute(...)` 时自动传入。 |
| `*dim` | int、tuple 或 list | 反转全部轴 | 建议用一个元组或列表指定完整排列。两个分开的整数表示交换两轴。负数从末尾计数。 |

## 返回值与排列规则

返回 `jt.Var`，保持数据类型和元素总数。完整排列必须正好包含每个输入轴一次。轴越界会引发 `IndexError`，遗漏或重复轴会引发 `RuntimeError`。反向传播按逆排列将梯度送回原来的位置。

原生 `permute` 和 [transpose](var-transpose.md) 绑定到同一函数。尤其要注意二维输入。`x.permute((0, 1))` 保持原顺序，`x.permute(0, 1)` 交换两轴。对于三维及以上输入，也可以把完整排列中的整数分开传入，例如 `x.permute(2, 0, 1)`。

## 示例

将时间轴从最后移到最前。逆排列通过查找各原轴在新顺序中的位置得到。若随后需要合并轴，[reshape](var-reshape.md) 可以处理非连续布局。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[[1, 2, 3], [10, 20, 30]]])
order = (2, 0, 1)
by_time = x.permute(order).sync()
assert by_time.location() == "cpu" and list(by_time.shape) == [3, 1, 2]
assert by_time.tolist() == [[[1, 10]], [[2, 20]], [[3, 30]]]
inverse = tuple(order.index(i) for i in range(x.ndim))
assert by_time.permute(inverse).tolist() == x.tolist()
matrix = x.squeeze(0)
assert matrix.permute((0, 1)).tolist() == matrix.tolist()
assert matrix.permute(0, 1).tolist() == [[1, 10], [2, 20], [3, 30]]
```
