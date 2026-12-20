# torch.min

`torch.min(input, *args, **kwargs)`

<!-- implementation -->

找出一组数中的最小值。指定轴时可以同时获取每组最小值所在的位置。传入第二个张量时，逐元素比较可用于给数值设置上限。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 用于比较的实数张量。沿轴寻找极值时，所选轴必须非空。 |
| `*args` | 位置参数 | 无 | 传入一个轴号和可选的 `keepdim`，或传入另一个张量进行逐元素比较。 |
| `**kwargs` | 关键字参数 | 无 | 可用 `dim`、`keepdim` 或 `other`。不要混用两种调用方式。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `dim` | int 或 None | `None` | 只接受单个归约轴，可用负数。未传 `dim` 时也可用 `axis`。 |
| `keepdim` | bool | `False` | 指定轴时，同时保留值和索引的归约轴，长度变为 1。全局归约时该选项不起作用。 |
| `other` | Tensor 或 None | `None` | 第二个张量。按广播规则逐元素取较小值。位置参数里的整数会被解释为轴号。 |

## 返回值与形状

| 调用 | 结果 |
|---|---|
| `torch.min(x)` | 零维张量，含全部元素的最小值。 |
| `torch.min(x, dim=d)` | 具名元组 `(values, indices)`。`values` 包含每组的最小值，`indices` 为沿轴 `d` 从零开始的 `torch.int64` 索引。两者形状相同，默认去掉该轴。 |
| `torch.min(x, other)` | 只返回一个张量，形状为两个输入广播后的形状。 |

兼容层保留了原生 Jittor 的 `keepdims` 写法。只要传入这个带 `s` 的关键字，就会走原生归约路径，只返回数值。若要索引，请用 `keepdim` 或 [`argmin`](torch-argmin.md)。只要数值且需要同时归约多个轴时可用 `torch.amin`。常规的三种调用都不会写入 `out`，应使用函数返回值。

## 示例：比较两条路线在各时段的用时

两行代表两条路线，每列代表一个时段。沿轴 0 归约就能找到各时段更快的路线。

```python
from jittor.compat.shim import activate
activate()
import torch

times = torch.tensor([[8., 6., 9.], [7., 8., 5.]], device="cpu")
values, routes = torch.min(times, dim=0)
assert values.sync().location() == "cpu" and tuple(values.shape) == (3,)
assert values.tolist() == [7., 6., 5.]
assert routes.dtype == torch.int64 and routes.tolist() == [1, 0, 1]
assert torch.min(times).item() == 5.
limit = torch.tensor([7., 7., 7.], device="cpu")
assert torch.min(times, other=limit).tolist() == [[7., 6., 7.], [7., 7., 5.]]
print(values.tolist(), routes.tolist())
```

```text
[7.0, 6.0, 5.0] [1, 0, 1]
```
