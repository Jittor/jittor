# torch.Tensor.max

`torch.Tensor.max(input, *args, **kwargs)`

<!-- implementation -->

找出一批数值中的最大值。可按列选出最高观测值及其行号，也可和另一个张量逐元素比较。与顶层 [`torch.max`](torch-max.md) 共用实现。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 调用 `x.max()` 时由 `x` 自动传入。直接调用 `torch.Tensor.max(x)` 时才显式提供。 |
| `*args` | 位置参数 | 无 | 省略时归约全部元素。传入整数轴号和可选的保留维度标志，或传另一个张量逐项比较。 |
| `**kwargs` | 关键字参数 | 无 | 接受下表中的选项。请分别使用按轴归约和逐元素比较两种写法。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `dim` | int 或 None | `None` | 要比较的单个轴，可为负数。省略 `dim` 时可用 `axis`。 |
| `keepdim` | bool | `False` | 指定轴后，保留该轴并将长度设为 1。全局归约时无效。 |
| `other` | Tensor 或 None | `None` | 形状可与 `x` 广播的第二个张量。逐项取较大值。位置参数中的整数会被解释为轴号。 |

## 返回值与重载

- `x.max()` 返回包含全局最大值的标量张量。
- `x.max(dim=d)` 返回具名元组 `(values, indices)`。`values` 为各组的最大值，`indices` 为从零开始的 `torch.int64` 轴内索引。两者形状相同，默认去掉被归约的轴。只需索引时可用 [`argmax`](torch-tensor-argmax.md)。
- `x.max(other)` 返回一个张量，形状由两者广播得到。

这里的 `keepdims` 与 `keepdim` 有不同的返回约定。传入带 `s` 的 `keepdims` 会转入原生 Jittor 归约，只返回值。要同时得到索引，请使用 `keepdim`。常规调用不会写入 `out` 缓冲区。

## 示例：找出每列的最高观测值

每行代表一个时间点，保留时间轴后，每列的最大值和相应行号都排成一行。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[4., 8.], [9., 2.], [7., 5.]], device="cpu")
peaks = x.max(dim=0, keepdim=True)
assert peaks.values.sync().location() == "cpu"
assert tuple(peaks.values.shape) == tuple(peaks.indices.shape) == (1, 2)
assert peaks.values.tolist() == [[9., 8.]]
assert peaks.indices.dtype == torch.int64 and peaks.indices.tolist() == [[1, 0]]
assert x.max().item() == 9.
print(peaks.values.tolist(), peaks.indices.tolist())
```

```text
[[9.0, 8.0]] [[1, 0]]
```
