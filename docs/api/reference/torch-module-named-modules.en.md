# torch.nn.Module.named_modules

`torch.nn.Module.named_modules(memo=None, prefix='', remove_duplicate=True)`

<!-- implementation -->

Traverse module paths and objects to locate a layer for modification or confirm whether several names refer to the same child.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `memo` | set or None | `None` | Creates a fresh set by default. With deduplication enabled, skip module objects already in the set and add newly visited objects. Entries are modules themselves. |
| `prefix` | str | `''` | Name reported for the root. A nonempty prefix joins child paths with an automatic dot. |
| `remove_duplicate` | bool | `True` | Report the first path to each module by default. Use `False` to retain multiple paths to shared modules and ignore `memo`. |

## Returns and paths

Returns an iterator of `(name, module)` pairs in depth-first order, visiting parents before children. The root defaults to the empty string. A nested path might be `encoder.proj`. With `prefix="net"` the two names become `net` and `net.encoder.proj`. The prefix changes only the reported names.

Share a `memo` set across traversals to skip previously visited objects. Call the method again after consuming an iterator. For a deduplicated list of module objects alone, see [`modules`](torch-module-modules.en.md). For parameter paths use [`named_parameters`](torch-module-named-parameters.en.md).

## Example checking two paths to one module

Record the deduplicated traversal in `memo`, then disable deduplication to check whether two names address the same layer.

```python
from jittor.compat.shim import activate
activate()
import torch

model = torch.nn.Module()
model.first = torch.nn.Linear(1, 1, device="cpu")
model.second = model.first
seen = set()
unique = list(model.named_modules(memo=seen, prefix="net"))
assert [name for name, layer in unique] == ["net", "net.first"]
assert seen == {model, model.first}
paths = dict(model.named_modules(remove_duplicate=False))
assert paths[""] is model and paths["first"] is paths["second"]
assert sorted(paths) == ["", "first", "second"]
print(sorted(paths))
```

```text
['', 'first', 'second']
```
