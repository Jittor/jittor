# torch.nn.Module.named_parameters

`torch.nn.Module.named_parameters(prefix='', recurse=True, remove_duplicate=True)`

<!-- implementation -->

List model parameters with their paths. Use names to select layers to freeze, build optimizer groups or locate shared weights.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `prefix` | str | `''` | A nonempty prefix is joined to the parameter path with a dot. For example, `prefix="net"` yields `net.head.weight`. |
| `recurse` | bool | `True` | Visit descendants by default. Set to `False` to report only directly owned parameters. |
| `remove_duplicate` | bool | `True` | By default, keep the first name for each object identity. Use `False` to report every registered path to a shared parameter. |

## Returns and names

Returns an iterator yielding `(name, parameter)` pairs. Dots separate module names and the local parameter name. A prefix only changes the reported path. The module attributes retain their original names. For keyed lookup, use `dict(model.named_parameters())`.

Frozen parameters are included and buffers are excluded. Declare weights on custom modules with `torch.nn.Parameter`. For parameters alone use [`parameters`](torch-module-parameters.en.md). The [`state_dict`](torch-module-state-dict.en.md) mapping keeps all registered paths to shared parameters, so it can have more keys.

## Example finding two names for one shared weight

Two attributes point to the same linear layer. The default lists one weight. With deduplication disabled both paths still point to the same object.

```python
from jittor.compat.shim import activate
activate()
import torch

root = torch.nn.Module()
root.left = torch.nn.Linear(2, 1, bias=False, device="cpu")
root.right = root.left
unique = dict(root.named_parameters(prefix="net"))
paths = dict(root.named_parameters(prefix="net", remove_duplicate=False))
assert list(unique) == ["net.left.weight"]
assert paths["net.left.weight"] is paths["net.right.weight"]
assert paths["net.left.weight"].numel() == 2
print(sorted(paths))
```

```text
['net.left.weight', 'net.right.weight']
```
