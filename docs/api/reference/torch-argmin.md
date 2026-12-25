# torch.argmin

`torch.argmin(input, dim=None, keepdim=False, keepdims=None, axis=None)`

<!-- implementation -->

返回最小值所在的索引。对于形状为 `(queries, candidates)` 的距离表，指定 `dim=1` 可为每个查询找到最近的候选项。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 要比较的实数张量。每个待比较的切片应至少包含一个元素。 |
| `dim` | int 或 None | `None` | 默认将整个输入展平。指定一个轴时，在每个切片内分别计数。可用负轴号。 |
| `keepdim` | bool | `False` | 保留被归约的轴，长度为 1。若未选轴且输入非标量，则所有轴都保留为 1。 |
| `keepdims` | bool 或 None | `None` | 非 `None` 时覆盖 `keepdim`。 |
| `axis` | int 或 None | `None` | 非 `None` 时覆盖 `dim`。 |

## 返回值与索引范围

返回从零开始的 `torch.int64` 索引张量。原生 `jittor.argmin` 返回 `(indices, values)`。兼容层只取索引。若还要最小值，可用 [`torch.min(input, dim=d)`](torch-min.md)，解包顺序为 `(values, indices)`。本函数不接受 `out`。

| 形状为 `(R, C)` 的输入 | 默认输出形状 | 索引的含义 |
|---|---|---|
| `dim=None` | `()` | 按行展平后的位置 `i`，可用 `divmod(i, C)` 还原行列号。 |
| `dim=0` | `(C,)` | 每列最小值的行号。 |
| `dim=-1` | `(R,)` | 每行最小值的列号。设 `keepdim=True` 后形状变为 `(R, 1)`。 |

CPU 上遇到多个相同的有限极值时取首次出现的位置。轴号越界或归约轴长度为零会引发 `IndexError`。标量输入可使用轴 0 或 -1，结果为标量索引 0。

## 示例：按查询选择最近的候选项

每行对应一个查询。保留候选轴后，可以用 `gather` 直接从距离表取出每行最小距离。

```python
from jittor.compat.shim import activate
activate()
import torch

distances = torch.tensor([[4., 2., 5.], [6., 3., 1.]], device="cpu")
nearest = torch.argmin(distances, dim=-1, keepdim=True)
assert nearest.sync().location() == "cpu" and nearest.dtype == torch.int64
assert tuple(nearest.shape) == (2, 1) and nearest.tolist() == [[1], [2]]
values = torch.gather(distances, 1, nearest)
assert values.tolist() == [[2.], [1.]]
assert torch.argmin(distances).item() == 5
print(nearest.tolist(), values.tolist())
```

```text
[[1], [2]] [[2.0], [1.0]]
```
