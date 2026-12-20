# torch.count_nonzero

`torch.count_nonzero(input, dim=None)`

<!-- implementation -->

统计不等于零的元素个数。例如，输入为形状 `(B, T)` 的有效位置掩码时，沿时间轴计数可以得到每个样本的有效长度。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 输入张量。布尔输入按 `True` 计数，数值输入按 `input != 0` 计数。 |
| `dim` | int、整数元组或 None | `None` | 指定一个或多个归约轴，可使用负轴号。默认统计整个张量。 |

## 返回值与判断规则

返回整数计数张量。默认得到形状为 `()` 的标量张量。指定轴时移除这些轴，例如对 `(B, H, W)` 输入沿 `(1, 2)` 归约得到 `(B,)`。当前接口没有 `keepdim` 或 `out` 参数。若要保留单个归约轴，可在结果上调用 `unsqueeze(dim)`。

正数、负数和 NaN 都会计入结果。想忽略接近零的浮点噪声时，先创建阈值掩码，例如 `torch.count_nonzero(x.abs() > 1e-5)`。如果只需判断是否存在匹配项，可用 [torch.any](torch-any.md)。若需要沿轴返回极值与位置，请用 [torch.min](torch-min.md) 或 [torch.max](torch-max.md)。

## 示例

第二行的正负数之和为零，但其中有两个非零元素。逐行统计后再核对总数。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[0., 3., 0.], [2., 0., -2.], [0., 0., 0.]], device="cpu")
counts = torch.count_nonzero(x, dim=1)
total = torch.count_nonzero(x)
assert counts.sync().location() == total.sync().location() == "cpu"
assert tuple(counts.shape) == (3,) and counts.tolist() == [1, 2, 0]
assert tuple(total.shape) == () and total.item() == 3
print(counts.tolist(), total.item())
```
