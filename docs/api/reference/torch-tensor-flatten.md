# torch.Tensor.flatten

`torch.Tensor.flatten(input, start_dim=0, end_dim=-1)`

<!-- implementation -->

把指定范围内的连续几个轴合并成一轴。卷积输出为 `(B, C, H, W)` 时，用 `x.flatten(1)` 保留批量轴，把每个样本变成长度为 `C*H*W` 的特征向量。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | torch.Tensor | 实例提供 | 调用方法时由左侧的张量自动传入。`x.flatten(1)` 的参数 1 指定起始轴。 |
| `start_dim` | int | `0` | 要合并的第一个轴。负数从末轴向前计数。 |
| `end_dim` | int | `-1` | 要合并的最后一个轴，包含该轴。默认合并到最后。 |

## 返回值与顺序

返回 `torch.Tensor`，新轴的长度等于所选各轴长度的乘积。前后的轴保持原顺序，数据类型和设备不变。转换负轴编号后，起始轴应小于或等于结束轴。默认调用会把所有轴合并为一维，标量会变成形状为 `(1,)` 的张量。

元素按当前逻辑顺序排列，范围内最后一轴变化最快。兼容层通过 [reshape](torch-tensor-reshape.md) 合并轴，步长允许时共享存储，必要时会复制。若特征需要按不同的轴顺序展开，先调用 [permute](torch-tensor-permute.md)。

## 示例

将两个样本的最后两轴合并。保留批量时得到两行特征，省略起始轴则得到一个向量。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], device="cpu")
features = x.flatten(1)
all_values = x.flatten()
assert tuple(features.shape) == (2, 4)
assert features.tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]]
assert tuple(all_values.shape) == (8,)
assert all_values.tolist() == [1, 2, 3, 4, 5, 6, 7, 8]
print(features.tolist())
```
