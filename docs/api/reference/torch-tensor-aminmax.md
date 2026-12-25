# torch.Tensor.aminmax

`torch.Tensor.aminmax(input, dim=None, keepdim=False)`

<!-- implementation -->

同时取得最小值和最大值，适合检查数据范围或计算极差。兼容层分别执行两次只返回数值的归约，再将两项结果放入具名元组。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 实数张量。调用 `x.aminmax()` 时由 `x` 自动传入，使用 `torch.Tensor.aminmax(x)` 时才需要显式传入。 |
| `dim` | int 或 None | `None` | 默认比较全部元素。指定一个轴时逐切片比较，负数从末轴向前数。 |
| `keepdim` | bool | `False` | 设为 `True` 时两个结果都保留归约轴，长度为 1。全局归约时所有轴都保留为 1。 |

## 返回值与形状

返回具名元组 `(min, max)`，可写 `lo, hi = x.aminmax()`，也可用 `result.min` 和 `result.max` 访问其中的张量。这里的字段是数值，没有索引。需要极值位置时请用 [`min`](torch-tensor-min.md) 和 [`max`](torch-tensor-max.md) 的单轴形式。

- 对形状 `(R, C)` 的输入，`x.aminmax()` 得到两个标量，`dim=1` 得到两个长度为 R 的向量。`dim=0, keepdim=True` 时两者形状都是 `(1, C)`。
- 对非标量输入，当前实现还会将轴元组交给原生归约。需要明确指定多个轴时也可分别调用 [`amin`](torch-tensor-amin.md) 和 [`amax`](torch-tensor-amax.md)。标量输入的显式轴只能是 0 或 -1。
- 方法不接受 `out`。要写入两个已有张量，可用顶层 [`torch.aminmax(x, dim=d, out=(lo, hi))`](torch-aminmax.md)，两个缓冲区的类型和设备须与输入相同。

## 示例：求每列的极差

每行是一次观测，沿第 0 轴取两个边界并做减法。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 7.], [4., 3.], [2., 9.]], device="cpu")
bounds = x.aminmax(dim=0, keepdim=True)
lo, hi = bounds
assert lo.sync().location() == hi.sync().location() == "cpu"
assert tuple(lo.shape) == tuple(hi.shape) == (1, 2)
assert bounds.min.tolist() == [[1., 3.]] and bounds.max.tolist() == [[4., 9.]]
assert (hi - lo).tolist() == [[3., 6.]]
print((hi - lo).tolist())
```

```text
[[3.0, 6.0]]
```
