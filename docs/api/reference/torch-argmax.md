# torch.argmax

`torch.argmax(input, dim=None, keepdim=False, keepdims=None, axis=None)`

<!-- implementation -->

返回最大值所在的索引。对于形状为 `(batch, classes)` 的分数，指定 `dim=1` 可为每条样本选择分数最高的类别。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 要比较的实数张量。每个待比较的切片应至少包含一个元素。 |
| `dim` | int 或 None | `None` | 默认将整个输入展平。指定一个轴时，在每个切片内分别计数。可用负轴号。 |
| `keepdim` | bool | `False` | 保留被归约的轴，长度为 1。若未选轴且输入非标量，则所有轴都保留为 1。 |
| `keepdims` | bool 或 None | `None` | 非 `None` 时覆盖 `keepdim`。 |
| `axis` | int 或 None | `None` | 非 `None` 时覆盖 `dim`。 |

## 返回值与索引范围

返回从零开始的 `torch.int64` 索引张量。原生 `jittor.argmax` 返回 `(indices, values)`。兼容层只取索引。若还要最大值，可用 [`torch.max(input, dim=d)`](torch-max.md)，解包顺序为 `(values, indices)`。本函数不接受 `out`。

| 形状为 `(R, C)` 的输入 | 默认输出形状 | 索引的含义 |
|---|---|---|
| `dim=None` | `()` | 按行展平后的位置 `i`，可用 `divmod(i, C)` 还原行列号。 |
| `dim=0` | `(C,)` | 每列最大值的行号。 |
| `dim=-1` | `(R,)` | 每行最大值的列号。设 `keepdim=True` 后形状变为 `(R, 1)`。 |

CPU 上遇到多个相同的有限极值时取首次出现的位置。轴号越界或归约轴长度为零会引发 `IndexError`。标量输入可使用轴 0 或 -1，结果为标量索引 0。

## 示例：比较逐行类别与全局位置

首行的类别 1 和 2 得分相同。全局最高分在第二行第一个位置，展平索引为 3。

```python
from jittor.compat.shim import activate
activate()
import torch

scores = torch.tensor([[2., 5., 5.], [7., 1., 4.]], device="cpu")
labels = torch.argmax(scores, dim=1)
flat = torch.argmax(scores, keepdim=True)
assert labels.sync().location() == "cpu" and labels.dtype == torch.int64
assert labels.tolist() == [1, 0]
assert tuple(flat.shape) == (1, 1) and flat.item() == 3
assert divmod(flat.item(), 3) == (1, 0)
print(labels.tolist(), flat.item())
```

```text
[1, 0] 3
```
