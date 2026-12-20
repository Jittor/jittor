# torch.aminmax

`torch.aminmax(input, dim=None, keepdim=False, *, out=None)`

<!-- implementation -->

同时取得最小值和最大值。适合查看一批观测值的变化范围，或者按通道检查每个特征的上下界。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 要比较的实数张量。被归约的轴必须非空。 |
| `dim` | int 或 None | `None` | 通常指定单个归约轴。默认比较所有元素。 |
| `keepdim` | bool | `False` | 保留归约轴，令其长度为 1。全局归约时可保留每个原始轴。 |
| `out` | 两个 Tensor 组成的元组或 None | `None` | 仅限关键字。依次提供最小值和最大值的目标缓冲区。 |

## 返回值与缓冲区

返回具名元组，可写成 `low, high = torch.aminmax(x)`，也可以读取 `result.min` 和 `result.max`。两项都是数值张量，形状相同。对形状为 `(B, C)` 的输入沿第 1 轴归约，默认两项都是 `(B,)`，保留轴后都是 `(B, 1)`。需要各自的位置时可分别使用 [torch.min](torch-min.md) 和 [torch.max](torch-max.md) 的单轴形式。

当前兼容层分别计算两种极值。使用 `out` 时，两个缓冲区的设备都须与输入一致，类型须与结果匹配。若形状不符，实现会尝试调整缓冲区大小，再写入结果。请提供两个独立、可写的张量。

## 示例

求每行的上下界，并用最大值减最小值得到极差。检查结果的两个字段确实指向传入的缓冲区。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[2., -1., 4.], [9., 3., 7.]], device="cpu")
low = torch.empty((2, 1), dtype=x.dtype, device="cpu")
high = torch.empty((2, 1), dtype=x.dtype, device="cpu")
bounds = torch.aminmax(x, dim=1, keepdim=True, out=(low, high))
assert bounds.min is low and bounds.max is high
assert low.sync().location() == high.sync().location() == "cpu"
assert tuple(low.shape) == tuple(high.shape) == (2, 1)
assert low.tolist() == [[-1.], [3.]] and high.tolist() == [[4.], [9.]]
assert (high - low).tolist() == [[5.], [6.]]
print(low.tolist(), high.tolist())
```
