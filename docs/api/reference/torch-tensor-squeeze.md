# torch.Tensor.squeeze

`torch.Tensor.squeeze(dim=None)`

<!-- implementation -->

删除长度为 1 的轴。模型为每个样本输出一个分数时，使用 `scores.squeeze(-1)` 将 `(B, 1)` 变成 `(B,)`。这样即使最后一批只有一个样本，也能保留批量轴。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `dim` | int、整数元组或列表、None | `None` | 只检查指定的原始轴。负数从末轴向前数，省略时检查所有轴。 |

## 返回值与边界情况

返回 `torch.Tensor`。仅移除被选中且长度为 1 的轴，元素顺序、数据类型和设备保持不变。选中长度大于 1 的轴不会删除任何元素。长度为 0 的轴也会保留，例如 `(0, 1, 3)` 调用 `squeeze()` 后得到 `(0, 3)`。

所有轴长度均为 1 时，`squeeze()` 返回形状为 `()` 的标量张量。多个轴按原始形状同时解析，重复指定同一个轴会触发 `RuntimeError`，越界则触发 `IndexError`。若要在指定位置重新插入长度为 1 的轴，可使用 [unsqueeze](torch-tensor-unsqueeze.md)。

## 示例

形状为 `(1, 2, 1)` 的输入代表一个样本的两个分数。只消去末轴可以保留批量维度。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[[10], [20]]], device="cpu")
scores = x.squeeze(-1)
vector = x.squeeze()
assert tuple(scores.shape) == (1, 2)
assert scores.tolist() == [[10, 20]]
assert tuple(vector.shape) == (2,) and vector.tolist() == [10, 20]
assert tuple(x.squeeze(1).shape) == (1, 2, 1)
print(scores.tolist(), vector.tolist())
```
