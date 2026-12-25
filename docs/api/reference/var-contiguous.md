# jittor.Var.contiguous

`jittor.Var.contiguous(x)`

<!-- implementation -->

按张量当前的逻辑顺序取得连续布局。转置或切片之后，逻辑上相邻的元素在存储中可能并不相邻。需要合并这些轴或交给要求连续布局的算子时，可先调用 `x.contiguous()`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 输入张量。`x.contiguous()` 自动传入调用对象，无需再传参数。 |

## 返回值与存储

返回连续布局的 `jt.Var`，保留形状、数据类型、轴顺序和各位置的值。连续性描述元素在存储中的排列方式。`x.transpose(0, 1).contiguous()` 保留转置后的形状和数值。

- 输入已经连续时，当前实现直接转发输入。结果可能与原张量共用存储。若要独立修改副本，请使用 `x.clone()`。
- 输入非连续时，算子按原有步长读取各元素并写入连续布局，可能需要额外内存。若只是换形状，[reshape](var-reshape.md) 已经按需处理连续性。
- `contiguous()` 保留梯度路径，同一位置的梯度直接传回输入。它不会把数据读回 Python。需要检查实际数值可用 `.tolist()` 或 [numpy](var-numpy.md)。

## 示例

转置矩阵后，先整理为连续布局，再用 [view](var-view.md) 拼成一行。结果按原矩阵的列依次排列。最后检查平方和对原输入的梯度。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1., 2., 3.], [4., 5., 6.]])
packed = x.transpose(0, 1).contiguous()
flat = packed.view(-1)
dx = jt.grad((flat * flat).sum(), x)
assert packed.sync().location() == "cpu"
assert list(packed.shape) == [3, 2]
assert flat.tolist() == [1., 4., 2., 5., 3., 6.]
assert dx.tolist() == [[2., 4., 6.], [8., 10., 12.]]
```
