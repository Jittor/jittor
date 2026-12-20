# torch.Tensor.argmin

`torch.Tensor.argmin(input, dim=None, keepdim=False, keepdims=None, axis=None)`

<!-- implementation -->

返回最小值的位置，例如找出距离矩阵中每列最近的参考点。方法 `x.argmin(dim=d)` 与 [`torch.argmin(x, dim=d)`](torch-argmin.md) 使用同一实现。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 由调用方法的张量 `x` 自动传入。通过类调用 `torch.Tensor.argmin(x)` 时显式传入。 |
| `dim` | int 或 None | `None` | 默认先展平所有元素。指定单个轴时，返回沿该轴的局部位置。负数从末轴算起。 |
| `keepdim` | bool | `False` | 保留被归约的轴，长度改为 1。省略 `dim` 时，非标量输入的每一轴都保留为 1。 |
| `keepdims` | bool 或 None | `None` | 非 `None` 时覆盖 `keepdim`。 |
| `axis` | int 或 None | `None` | 非 `None` 时覆盖 `dim`。 |

## 返回值与形状

返回 `torch.int64` 索引张量，编号从零开始。原生 [`jittor.argmin`](argmin.md) 返回 `(indices, values)`，此方法只给出索引。若要同时得到最小值，请用 [`x.min(dim=d)`](torch-tensor-min.md)，解包顺序为 `(values, indices)`。当前不支持 `out`。

形状为 `(R, C)` 时，`dim=0` 得到每列的行号，形状为 `(C,)`。`dim=1` 得到每行的列号，形状为 `(R,)`。全局归约得到一个展平索引 i，可用 `divmod(i, C)` 还原行列号。标量输入选择轴 0 或 -1 时得到标量索引 0。

CPU 上若有多个相同的有限最小值，返回首次出现的位置。轴越界或被选轴为空时引发 `IndexError`。

## 示例：区分列内索引与展平索引

每列选择一个参考点。全局最短距离位于第 1 行第 1 列，展平位置为 4。

```python
from jittor.compat.shim import activate
activate()
import torch

dist = torch.tensor([[2., 6., 8.], [4., 1., 3.]], device="cpu")
rows = dist.argmin(dim=0)
assert rows.sync().location() == "cpu" and rows.dtype == torch.int64
assert tuple(rows.shape) == (3,) and rows.tolist() == [0, 1, 1]
position = dist.argmin().item()
assert position == 4 and divmod(position, 3) == (1, 1)
print(rows.tolist(), position)
```

```text
[0, 1, 1] 4
```
