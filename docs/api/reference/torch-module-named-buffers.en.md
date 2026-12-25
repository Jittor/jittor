# torch.nn.Module.named_buffers

`torch.nn.Module.named_buffers(prefix='', recurse=True, remove_duplicate=True)`

<!-- implementation -->

Visit buffers by name, including running statistics, fixed masks and caches that can be recomputed. Both persistent and nonpersistent tensors added with [`register_buffer`](torch-module-register-buffer.en.md) appear here.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `prefix` | str | `''` | A nonempty prefix is followed by a dot before each path. Use a name such as `'net'`. |
| `recurse` | bool | `True` | Include child modules by default. Use `False` to inspect this module alone. |
| `remove_duplicate` | bool | `True` | When one tensor is registered under multiple names, keep its first name by default. Use `False` for all paths. |

## Returns and persistence

Returns an iterator of `(name, buffer)` pairs. Each value is the tensor currently held by the module. Placeholders registered as `None` are skipped. Distinct tensors with equal contents each appear in the output.

The [`state_dict`](torch-module-state-dict.en.md) mapping contains persistent buffers and parameters. Use this method for runtime caches and [`named_parameters`](torch-module-named-parameters.en.md) for weights available to optimizers.

## Example distinguishing model state from a temporary cache

The root has a counter and a child has a nonpersistent cache. Recursive traversal sees both, while state export keeps only the counter.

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
