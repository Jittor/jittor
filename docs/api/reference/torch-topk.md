# torch.topk

`torch.topk(input, k, dim=-1, largest=True, sorted=True, *, out=None)`

<!-- implementation -->

从每个切片中选出最大的 k 项，或用 `largest=False` 选出最小的 k 项。同时返回这些值在原张量中的位置，适合保留候选类别或寻找距离最近的样本。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 待比较的实数张量。 |
| `k` | int | 必填 | 每个切片保留的项数。非标量输入须满足 `0 <= k <= input.shape[dim]`，否则引发 `RuntimeError`。 |
| `dim` | int | `-1` | 选择轴，默认最后一轴。支持负轴号，越界时引发 `IndexError`。 |
| `largest` | bool | `True` | 设为 `False` 时选择最小的 k 项。 |
| `sorted` | bool | `True` | 默认按从大到小排列，选择最小项时按从小到大排列。设为 `False` 时不应依赖顺序，当前实现仍可能给出有序结果。 |
| `out` | 两个 Tensor 或 None | `None` | 仅限关键字。传入 `(values, indices)`，两者都须与输入同设备。值的类型须与输入一致，索引须为 `torch.int64`。兼容层按需调整形状并写入。 |

## 返回值与边界

返回具名元组 `(values, indices)`。两个字段形状相同，非标量输入将 `dim` 轴的长度替换为 k，其余维度不变。`values` 保留输入类型，`indices` 是沿该轴从零开始的 `torch.int64` 索引。可以交给 [`gather`](torch-gather.md) 在同一轴上读取原值。并列项的相对顺序不保证稳定。

- 对非标量输入，`k=0` 返回所选轴长度为零的两个张量。选择空轴时只有 `k=0` 有效。
- 标量输入只接受轴 0 或 -1。当前实现对 `k=0` 和 `k=1` 均返回标量值及标量索引 0。
- 原生 [`jittor.topk`](topk.md) 的 `dim` 默认写作 `None`。兼容层请使用整数轴号，省略时选择最后一轴。

## 示例：找出每个查询最近的两个候选项

每行保存一次查询的三个距离。按距离从小到大返回两项，并核对索引能否取回相同的值。

```python
from jittor.compat.shim import activate
activate()
import torch

dist = torch.tensor([[5., 2., 3.], [1., 8., 4.]], device="cpu")
nearest = torch.topk(dist, 2, dim=1, largest=False)
assert nearest.values.sync().location() == "cpu"
assert tuple(nearest.values.shape) == tuple(nearest.indices.shape) == (2, 2)
assert nearest.indices.dtype == torch.int64
assert nearest.indices.tolist() == [[1, 2], [0, 2]]
assert nearest.values.tolist() == [[2., 3.], [1., 4.]]
assert torch.gather(dist, 1, nearest.indices).tolist() == nearest.values.tolist()
print(nearest.indices.tolist())
```

```text
[[1, 2], [0, 2]]
```
