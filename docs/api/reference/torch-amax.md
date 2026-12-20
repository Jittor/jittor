# torch.amax

`torch.amax(input, dim=None, keepdim=False, keepdims=None, axis=None)`

<!-- implementation -->

同时沿一个或多个轴找最大值。对形状为 `(B, T, C)` 的分数，沿批量轴和时间轴一起归约可以找出每个类别的最高分。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 用于比较的实数张量。每个归约轴都必须非空。 |
| `dim` | int、整数元组或 None | `None` | 指定一个轴或同时归约多个轴。允许负轴号，默认比较全部元素。 |
| `keepdim` | bool | `False` | 让每个归约轴的长度变为 1，便于把结果广播回输入。 |
| `keepdims` | bool 或 None | `None` | 兼容拼写。传入布尔值时覆盖 `keepdim`。 |
| `axis` | int、整数元组或 None | `None` | 兼容层提供的别名。指定非空值时覆盖 `dim`。 |

## 返回值与形状

返回一个包含最大值的 `torch.Tensor`。默认移除被归约的轴，全部归约得到形状为 `()` 的标量张量。保留轴时，输入和输出的秩相同。

若还需沿一个轴返回下标，使用 [torch.max](torch-max.md) 的 `dim` 调用形式，按 `values, indices` 的顺序解包。`torch.amax` 支持多轴归约，不接受另一个张量做逐元素比较，也没有 `out` 参数。浮点输入存在并列最大值时，反向传播在这些位置之间平均分配梯度。

## 示例

沿不相邻的第 0 轴和第 2 轴求最大值，只保留时间轴。再省略轴参数求整批的最高分。

```python
from jittor.compat.shim import activate
activate()
import torch

scores = torch.tensor([[[1., 4.], [3., 2.]], [[6., 5.], [8., 7.]]], device="cpu")
peaks = torch.amax(scores, dim=(0, 2))
highest = torch.amax(scores)
assert peaks.sync().location() == "cpu"
assert tuple(peaks.shape) == (2,) and peaks.tolist() == [6., 8.]
assert tuple(highest.shape) == () and highest.item() == 8.
print(peaks.tolist(), highest.item())
```
