# torch.Tensor.amin

`torch.Tensor.amin(input, dim=None, keepdim=False, keepdims=None, axis=None)`

<!-- implementation -->

只取每个切片中的最小值。可以同时归约多个轴，例如比较每条记录在多个时间点和通道中的最低读数。`x.amin(dim=d)` 与 [`torch.amin(x, dim=d)`](torch-amin.md) 使用同一实现。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 待比较的实数张量。调用 `x.amin()` 时由 `x` 自动传入。通过 `torch.Tensor.amin(x)` 调用时显式传入。 |
| `dim` | int、整数序列或 None | `None` | 默认归约全部元素。支持负轴号以及由多个轴组成的元组或列表。 |
| `keepdim` | bool | `False` | 默认删除归约轴。设为 `True` 时保留这些轴，长度变为 1。 |
| `keepdims` | bool 或 None | `None` | 非 `None` 时覆盖 `keepdim`，仍然只返回数值。 |
| `axis` | int、整数序列或 None | `None` | 非 `None` 时覆盖 `dim`。 |

## 返回值与并列极值

返回单个张量。默认得到标量。输入形状为 `(B, H, W)` 时，`dim=(1, 2)` 得到 `(B,)`，同时传入 `keepdim=True` 则得到 `(B, 1, 1)`。被归约的轴必须非空。当前方法没有 `dtype` 或 `out` 参数。

对于可求导的浮点输入，若一组内有 r 个元素并列取得有限最小值，这组的上游梯度会在它们之间平分，其余位置得到零。若还需要选中位置的索引，单轴归约可用 [`x.min(dim=d)`](torch-tensor-min.md)。若要同时取得最大值与最小值，可用 [`aminmax`](torch-tensor-aminmax.md)。

## 示例：沿行寻找最低读数

对两行最小值求和。首行的两个最低读数平分梯度，第二行的最低读数独自获得梯度。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 3., 1.], [5., 2., 4.]], device="cpu", requires_grad=True)
low = x.amin(dim=1)
assert low.sync().location() == "cpu" and tuple(low.shape) == (2,)
assert low.detach().tolist() == [1., 2.]
low.sum().backward()
assert x.grad.tolist() == [[0.5, 0., 0.5], [0., 1., 0.]]
print(x.grad.tolist())
```

```text
[[0.5, 0.0, 0.5], [0.0, 1.0, 0.0]]
```
