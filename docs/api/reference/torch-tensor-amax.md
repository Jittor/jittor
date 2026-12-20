# torch.Tensor.amax

`torch.Tensor.amax(input, dim=None, keepdim=False, keepdims=None, axis=None)`

<!-- implementation -->

只取每个切片中的最大值。可以同时归约多个轴，例如为每张图片找出所有像素中的最大响应。`x.amax(dim=d)` 与 [`torch.amax(x, dim=d)`](torch-amax.md) 使用同一实现。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 待比较的实数张量。调用 `x.amax()` 时由 `x` 自动传入。通过 `torch.Tensor.amax(x)` 调用时显式传入。 |
| `dim` | int、整数序列或 None | `None` | 默认归约全部元素。支持负轴号以及由多个轴组成的元组或列表。 |
| `keepdim` | bool | `False` | 默认删除归约轴。设为 `True` 时保留这些轴，长度变为 1。 |
| `keepdims` | bool 或 None | `None` | 非 `None` 时覆盖 `keepdim`，仍然只返回数值。 |
| `axis` | int、整数序列或 None | `None` | 非 `None` 时覆盖 `dim`。 |

## 返回值与并列极值

返回单个张量。默认得到标量。输入形状为 `(B, H, W)` 时，`dim=(1, 2)` 得到 `(B,)`，同时传入 `keepdim=True` 则得到 `(B, 1, 1)`。被归约的轴必须非空。当前方法没有 `dtype` 或 `out` 参数。

对于可求导的浮点输入，若一组内有 r 个元素并列取得有限最大值，这组的上游梯度会在它们之间平分，其余位置得到零。若还需要选中位置的索引，单轴归约可用 [`x.max(dim=d)`](torch-tensor-max.md)。若要同时取得最大值与最小值，可用 [`aminmax`](torch-tensor-aminmax.md)。

## 示例：两个空间轴上的最大响应

第一张图有两个并列最大值，各得到一半梯度。第二张图只有一个最大值，获得完整梯度。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[[5., 1.], [2., 5.]], [[1., 4.], [2., 3.]]],
                 device="cpu", requires_grad=True)
peaks = x.amax(dim=(1, 2), keepdim=True)
assert peaks.sync().location() == "cpu" and tuple(peaks.shape) == (2, 1, 1)
assert peaks.detach().tolist() == [[[5.]], [[4.]]]
peaks.sum().backward()
assert x.grad.tolist() == [[[0.5, 0.], [0., 0.5]], [[0., 1.], [0., 0.]]]
print(x.grad.tolist())
```

```text
[[[0.5, 0.0], [0.0, 0.5]], [[0.0, 1.0], [0.0, 0.0]]]
```
