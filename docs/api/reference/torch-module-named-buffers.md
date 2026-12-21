# torch.nn.Module.named_buffers

`torch.nn.Module.named_buffers(prefix='', recurse=True, remove_duplicate=True)`

<!-- implementation -->

按名称遍历模块持有的缓冲区，例如运行统计量、固定掩码和可重新计算的缓存。通过 [`register_buffer`](torch-module-register-buffer.md) 注册的持久与非持久缓冲区都能在这里看到。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `prefix` | str | `''` | 非空时在路径前加此前缀和一个点，建议传 `'net'` 这样的名称。 |
| `recurse` | bool | `True` | 默认包含子模块的缓冲区。设为 `False` 只检查当前模块。 |
| `remove_duplicate` | bool | `True` | 同一个张量在多个名称下注册时，默认只列出首次出现的名称。设为 `False` 保留各条路径。 |

## 返回值与持久性

返回产生 `(name, buffer)` 的迭代器。每个值都是模块当前持有的张量。注册为 `None` 的占位属性没有对应张量，遍历时跳过。不同张量即便内容相同也分别返回。

[`state_dict`](torch-module-state-dict.md) 中只包含持久缓冲区和参数。检查运行时缓存请用本方法，检查优化器可见的权重请用 [`named_parameters`](torch-module-named-parameters.md)。

## 示例：区分模型状态与临时缓存

根模块保存一个计数器，子模块保存一个非持久缓存。递归遍历可见两者，导出状态时只保存计数器。

```python
from jittor.compat.shim import activate
activate()
import torch

model = torch.nn.Module()
model.block = torch.nn.Module()
model.register_buffer("count", torch.tensor([3], device="cpu"))
model.block.register_buffer("cache", torch.tensor([2., 4.], device="cpu"), persistent=False)
items = dict(model.named_buffers(prefix="net"))
assert sorted(items) == ["net.block.cache", "net.count"]
assert items["net.block.cache"].tolist() == [2., 4.]
assert list(dict(model.named_buffers(recurse=False))) == ["count"]
assert list(model.state_dict()) == ["count"]
print(sorted(items))
```

```text
['net.block.cache', 'net.count']
```
