# torch.Tensor.unsqueeze

`torch.Tensor.unsqueeze(dim)`

<!-- implementation -->

在指定位置插入一个长度为 1 的轴。常见用途是给单张 `(C, H, W)` 图像添加批量轴，或将一组权重排成一列，按行缩放矩阵。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `dim` | int | 必填 | 新轴在结果中的位置。输入秩为 R 时，可取 `[-R-1, R]` 范围内的整数。 |

## 返回值与广播

返回秩为 `R+1` 的 `torch.Tensor`。新轴长度为 1，原有各轴的顺序和长度不变。元素总数、数据类型和设备保持不变。普通连续张量可直接共享存储，无需重复元素。

`dim=0` 在开头插入，`dim=-1` 在末尾插入。负数按照输出秩换算，因此 `-1` 等价于 R。对长度为 B 的向量，`unsqueeze(0)` 得到 `(1, B)`，`unsqueeze(-1)` 得到 `(B, 1)`。后者适合和 `(B, H)` 矩阵相乘，为每个样本应用一个权重。可用 [squeeze](torch-tensor-squeeze.md) 移除新轴。

## 示例

把两个权重变成一列，分别乘到两个样本的全部特征上。

```python
from jittor.compat.shim import activate
activate()
import torch

weights = torch.tensor([2., 3.], device="cpu")
features = torch.tensor([[1., 2., 3.], [4., 5., 6.]], device="cpu")
column = weights.unsqueeze(-1)
scaled = features * column
assert tuple(column.shape) == (2, 1) and column.tolist() == [[2.], [3.]]
assert tuple(scaled.shape) == (2, 3)
assert scaled.tolist() == [[2., 4., 6.], [12., 15., 18.]]
print(scaled.tolist())
```
