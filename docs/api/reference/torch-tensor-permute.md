# torch.Tensor.permute

`torch.Tensor.permute(*dims)`

<!-- implementation -->

按指定次序重新排列所有轴。例如把图像批次从 `(N, H, W, C)` 转成卷积常用的 `(N, C, H, W)`，使用 `x.permute(0, 3, 1, 2)`。如果只交换两轴，也可使用 [transpose](torch-tensor-transpose.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*dims` | 整数或整数序列 | 必填 | 按输出轴的顺序列出对应的输入轴编号，可逐个传入或传入一个元组。负数从末轴往前数。 |

## 返回值与索引

返回共享存储的张量视图。输出第 i 轴的长度和步长分别取自输入的 `dims[i]` 轴。交换轴不会改变数据类型和设备，但视图可能变为非连续。下游若要求连续存储，可调用 [contiguous](torch-tensor-contiguous.md)。

每个输入轴必须恰好出现一次。三维张量的 `-1` 等于轴 2，所以 `x.permute(0, 2, -1)` 重复使用了同一轴。仅用 `reshape` 改成相同的目标形状也不能实现换轴后的索引对应关系。

## 示例

图像有一行、两个像素，每个像素三个通道。将通道移到第二轴后，每个通道都按像素的原始顺序排列。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[[[1, 2, 3], [4, 5, 6]]]], device="cpu")
y = x.permute(0, 3, 1, 2)
assert tuple(y.shape) == (1, 3, 1, 2)
assert y.tolist() == [[[[1, 4]], [[2, 5]], [[3, 6]]]]
assert y.data_ptr() == x.data_ptr()
assert y.permute(0, 2, 3, 1).tolist() == x.tolist()
print(y.tolist())
```
