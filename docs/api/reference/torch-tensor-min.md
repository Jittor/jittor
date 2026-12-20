# torch.Tensor.min

`torch.Tensor.min(input, *args, **kwargs)`

<!-- implementation -->

找出一批数值中的最小值。可按行选出最低成本及其列号，也可用逐元素比较为数据设置上限。与顶层 [`torch.min`](torch-min.md) 共用实现。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 调用 `x.min()` 时由 `x` 自动传入。直接调用 `torch.Tensor.min(x)` 时才显式提供。 |
| `*args` | 位置参数 | 无 | 省略时归约全部元素。传入整数轴号和可选的保留维度标志，或传另一个张量逐项比较。 |
| `**kwargs` | 关键字参数 | 无 | 接受下表中的选项。请分别使用按轴归约和逐元素比较两种写法。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `dim` | int 或 None | `None` | 要比较的单个轴，可为负数。省略 `dim` 时可用 `axis`。 |
| `keepdim` | bool | `False` | 指定轴后，保留该轴并将长度设为 1。全局归约时无效。 |
| `other` | Tensor 或 None | `None` | 形状可与 `x` 广播的第二个张量。逐项取较小值。位置参数中的整数会被解释为轴号。 |

## 返回值与重载

- `x.min()` 返回包含全局最小值的标量张量。
- `x.min(dim=d)` 返回具名元组 `(values, indices)`。`values` 为各组的最小值，`indices` 为从零开始的 `torch.int64` 轴内索引。两者形状相同，默认去掉被归约的轴。只需索引时可用 [`argmin`](torch-tensor-argmin.md)。
- `x.min(other)` 返回一个张量，形状由两者广播得到。

这里的 `keepdims` 与 `keepdim` 有不同的返回约定。传入带 `s` 的 `keepdims` 会转入原生 Jittor 归约，只返回值。要同时得到索引，请使用 `keepdim`。常规调用不会写入 `out` 缓冲区。

## 示例：选择成本最低的方案

每行记录三种方案的成本。取出各行最低成本和对应方案，再用逐元素比较限制成本上限。

```python
from jittor.compat.shim import activate
activate()
import torch

cost = torch.tensor([[4., 2., 9.], [1., 6., 3.]], device="cpu")
best, choice = cost.min(dim=1)
assert best.sync().location() == "cpu" and tuple(best.shape) == (2,)
assert best.tolist() == [2., 1.] and choice.tolist() == [1, 0]
limit = torch.tensor([5., 5., 5.], device="cpu")
assert cost.min(limit).tolist() == [[4., 2., 5.], [1., 5., 3.]]
print(best.tolist(), choice.tolist())
```

```text
[2.0, 1.0] [1, 0]
```
