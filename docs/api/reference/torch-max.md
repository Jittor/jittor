# torch.max

`torch.max(input, *args, **kwargs)`

<!-- implementation -->

找出最高分及其位置，或比较两组对应的分数。传入一个张量时默认取全局最大值，指定类别轴时还会给出每条记录的获胜类别。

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
| `other` | Tensor 或 None | `None` | 第二个张量。按广播规则逐元素取较大值。位置参数里的整数会被解释为轴号。 |

## 返回值与形状

| 调用 | 结果 |
|---|---|
| `torch.max(x)` | 零维张量，含全部元素的最大值。 |
| `torch.max(x, dim=d)` | 具名元组 `(values, indices)`。`values` 包含每组的最大值，`indices` 为沿轴 `d` 从零开始的 `torch.int64` 索引。两者形状相同，默认去掉该轴。 |
| `torch.max(x, other)` | 只返回一个张量，形状为两个输入广播后的形状。 |

兼容层保留了原生 Jittor 的 `keepdims` 写法。只要传入这个带 `s` 的关键字，就会走原生归约路径，只返回数值。若要索引，请用 `keepdim` 或 [`argmax`](torch-argmax.md)。只要数值且需要同时归约多个轴时可用 `torch.amax`。常规的三种调用都不会写入 `out`，应使用函数返回值。

## 示例：选择每个样本的最高分

按行选出最高分和类别编号，再与每类的参考分数逐项比较。

```python
from jittor.compat.shim import activate
activate()
import torch

scores = torch.tensor([[2., 7., 1.], [9., 4., 6.]], device="cpu")
best = torch.max(scores, dim=-1, keepdim=True)
assert best.values.sync().location() == "cpu" and tuple(best.values.shape) == (2, 1)
assert best.values.tolist() == [[7.], [9.]]
assert best.indices.dtype == torch.int64 and best.indices.tolist() == [[1], [0]]
assert torch.max(scores).item() == 9.
reference = torch.tensor([3., 5., 2.], device="cpu")
assert torch.max(scores, reference).tolist() == [[3., 7., 2.], [9., 5., 6.]]
print(best.values.tolist(), best.indices.tolist())
```

```text
[[7.0], [9.0]] [[1], [0]]
```
