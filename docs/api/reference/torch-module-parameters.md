# torch.nn.Module.parameters

`torch.nn.Module.parameters(recurse=True)`

<!-- implementation -->

取得模块的参数，常用于构造优化器或统计模型大小。若需要按名称选择参数，请用 [`named_parameters`](torch-module-named-parameters.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `recurse` | bool | `True` | 默认包含所有子模块的参数。设为 `False` 时只列出直接属于当前模块的参数。 |

## 返回值与遍历

返回一个可迭代、可按下标访问的参数集合，支持 `next(model.parameters())` 和 `len(model.parameters())`。直接调用 `next` 会推进当前集合的读取位置。需要再次完整遍历时，可重新调用本方法或先保存 `list(model.parameters())`。无参数模块的集合为空。

- 每个对象只返回一次，即使两个层共享同一权重。得到的是模型中的参数对象，修改它会影响后续计算。
- 冻结的参数仍然列出。若只统计可训练元素，可用 `sum(p.numel() for p in model.parameters() if p.requires_grad)`。
- [`register_buffer`](torch-module-register-buffer.md) 注册的缓冲区不在结果中。若要保存参数和持久缓冲区，使用 [`state_dict`](torch-module-state-dict.md)。

## 示例：区分参数个数和元素个数

线性层含一个两元素权重和一个单元素偏置。冻结偏置后仍可遍历两个对象。

```python
from jittor.compat.shim import activate
activate()
import torch

model = torch.nn.Module()
model.head = torch.nn.Linear(2, 1, device="cpu")
model.head.bias.requires_grad_(False)
params = model.parameters()
assert len(model.parameters(recurse=False)) == 0
assert len(params) == 2 and all(p.device.type == "cpu" for p in params)
sizes = sorted(p.numel() for p in params)
trainable = sum(p.numel() for p in params if p.requires_grad)
assert sizes == [1, 2] and trainable == 2
print(sizes, trainable)
```

```text
[1, 2] 2
```
