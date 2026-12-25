# torch.Tensor.contiguous

`torch.Tensor.contiguous(memory_format=None)`

<!-- implementation -->

让张量按指定的内存格式连续存放。若 [transpose](torch-tensor-transpose.md) 后的步长无法直接合并，可以用 `x.contiguous().view(-1)` 按当前逻辑顺序展平。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `memory_format` | 内存格式或 None | `None` | 默认采用 `torch.contiguous_format`。五维张量还可以指定 `torch.channels_last_3d`。 |

## 返回值与兼容范围

返回形状、数据类型、设备和索引对应值都保持不变的 `torch.Tensor`。若已经符合目标布局，直接返回原对象。否则按逻辑索引顺序将值写到符合目标布局的新存储。要保证得到独立副本，可使用 `clone()`。

- 默认格式下，二维矩阵的相邻列通常在内存中相邻。转置后调用 `contiguous()` 将转置后的行连续存放，仍然保留转置后的形状。
- `torch.channels_last_3d` 要求五维输入。逻辑轴保持 `(N, C, D, H, W)`，物理存储顺序为 `(N, D, H, W, C)`。
- 当前兼容层的此方法对 `torch.channels_last` 等其他格式抛出 `NotImplementedError`。仅想修改逻辑轴顺序时使用 [permute](torch-tensor-permute.md)。

## 示例

交换两轴时，张量与原矩阵共享存储。随后生成的连续张量仍是三行两列，步长变为 `(2, 1)`。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1, 2, 3], [4, 5, 6]], device="cpu")
t = x.transpose(0, 1)
packed = t.contiguous()
assert not t.is_contiguous() and packed.is_contiguous()
assert tuple(packed.shape) == (3, 2) and tuple(packed.stride()) == (2, 1)
assert packed.tolist() == [[1, 4], [2, 5], [3, 6]]
assert packed.data_ptr() != t.data_ptr()
assert packed.contiguous() is packed
print(packed.tolist())
```
