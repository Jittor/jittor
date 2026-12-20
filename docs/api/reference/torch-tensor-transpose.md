# torch.Tensor.transpose

`torch.Tensor.transpose(dim0, dim1)`

<!-- implementation -->

交换两个轴，其他轴保持原来的位置。对形状为 `(B, M, N)` 的一批矩阵，`x.transpose(-2, -1)` 会分别转置每个样本，得到 `(B, N, M)`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `dim0` | int | 必填 | 要交换的第一个轴，按原张量编号。 |
| `dim1` | int | 必填 | 要交换的第二个轴，按原张量编号。两个参数都可使用负数。 |

## 返回值与存储

返回共享存储的 `torch.Tensor` 视图，交换两个轴的长度和步长。数据类型与设备保持不变。有限制的原地操作仍需遵守自动求导规则。转置复数矩阵时元素值保持原样，若需要共轭转置，可再调用 `conj()`。

对于秩为 R 的非标量，轴编号范围为 `[-R, R-1]`。交换同一轴时索引关系不变。兼容层也保留了接收完整轴排列的扩展写法。跨框架代码可以用 [permute](torch-tensor-permute.md) 明确指定所有轴的顺序。

## 示例

把一批矩阵的最后两轴交换。第一个矩阵的第一列变成第一行，第二个矩阵仍留在原来的批量位置。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[[1, 2, 3], [4, 5, 6]],
                  [[7, 8, 9], [10, 11, 12]]], device="cpu")
y = x.transpose(-2, -1)
assert tuple(y.shape) == (2, 3, 2)
assert y.tolist() == [[[1, 4], [2, 5], [3, 6]],
                      [[7, 10], [8, 11], [9, 12]]]
assert y.data_ptr() == x.data_ptr()
print(tuple(y.shape))
```
