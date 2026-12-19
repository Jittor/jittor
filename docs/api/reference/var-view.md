# jittor.Var.view

`jittor.Var.view(x, *shape)`

<!-- implementation -->

用兼容现有存储步长的形状查看同一组元素。常用于把特征轴拆成多个子轴。例如将 `(B, T, 12)` 拆为 `(B, T, 3, 4)`，每个词元有 3 组特征，每组 4 个值。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 源张量。调用 `x.view(...)` 时由方法自动传入。 |
| `*shape` | int、tuple 或 list | 目标形状 | 逐维传入整数或传入一个形状序列。元素总数须保持不变，最多用一个 `-1` 推断维度。 |

## 返回值与存储

返回 `jt.Var` 视图，保持数据类型和元素的逻辑顺序。视图可与原张量共享存储，需要独立修改数据时请用 `.clone()`。反向传播按元素对应关系将梯度映射回输入形状。

连续输入一般可直接拆分或合并轴。对于非连续输入，即使元素总数相同，目标形状也可能要求跨越无法合并的存储步长。此时 `view` 会报告形状不兼容。可先调用 [contiguous](var-contiguous.md)，或让 [reshape](var-reshape.md) 自动处理布局。

## 示例

将每个位置的四个特征拆成两组。拆分后用 [permute](var-permute.md) 把组轴移到位置轴之前，再把每组展平。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1, 2, 3, 4], [5, 6, 7, 8]])
grouped = x.view(2, 2, -1).sync()
assert grouped.location() == "cpu"
assert list(grouped.shape) == [2, 2, 2]
assert grouped.tolist()[1] == [[5, 6], [7, 8]]
rows = grouped.permute((1, 0, 2)).contiguous().view(2, 4)
assert rows.tolist() == [[1, 2, 5, 6], [3, 4, 7, 8]]
```
