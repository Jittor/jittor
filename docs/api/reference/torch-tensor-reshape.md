# torch.Tensor.reshape

`torch.Tensor.reshape(*shape)`

<!-- implementation -->

按当前逻辑顺序把元素重新分组。例如把形状为 `(B, T, H)` 的特征变为 `(B*T, H)`，可以用 `x.reshape(-1, H)`，每行仍对应一个时间步的特征。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*shape` | 整数或整数序列 | 必填 | 目标形状。可写成 `x.reshape(2, 3)` 或 `x.reshape((2, 3))`。至多用一个 `-1` 让框架推断该维长度。 |

## 返回值与存储

返回与输入元素总数、数据类型和设备相同的 `torch.Tensor`。若已知维度的乘积无法整除非空输入的元素总数，就无法推断 `-1`。例如 6 个元素不能变为 `(4, -1)`。

兼容层先尝试按原步长创建视图。若新形状无法沿用当前存储布局，会按当前索引顺序复制为连续数据。要保证结果共享存储，可用 [view](torch-tensor-view.md) 并处理步长不兼容的情况。需要独立修改时可用 `clone()`。

## 示例

同一个矩阵先直接展平，再交换两轴后展平。两次都得到 6 个元素，但第二次按原矩阵的列读取，需要新的存储。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1, 2, 3], [4, 5, 6]], device="cpu")
rows = x.reshape(-1)
cols = x.transpose(0, 1).reshape(-1)
assert tuple(rows.shape) == tuple(cols.shape) == (6,)
assert rows.tolist() == [1, 2, 3, 4, 5, 6]
assert cols.tolist() == [1, 4, 2, 5, 3, 6]
assert rows.data_ptr() == x.data_ptr()
assert cols.data_ptr() != x.data_ptr()
print(rows.tolist(), cols.tolist())
```
