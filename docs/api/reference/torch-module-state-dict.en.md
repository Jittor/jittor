# torch.nn.Module.state_dict

`torch.nn.Module.state_dict(to=None, recurse=True, destination=None, prefix='', keep_vars=None)`

<!-- implementation -->

Collect parameters and persistent buffers for inspection or use with [`load_state_dict`](torch-module-load-state-dict.en.md). The method creates an in-memory mapping. Saving it to a file is a separate operation.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `to` | str or None | `None` | Native extension. Returns tensors by default. Use `'numpy'` for `.numpy()` on each value or `'torch'` for a NumPy round trip through the active `torch.from_numpy`. |
| `recurse` | bool | `True` | Include descendants. Set to `False` for state owned directly by this module. |
| `destination` | Mutable mapping or None | `None` | Update and return a supplied mapping, replacing matching keys and retaining unrelated entries. Use `destination=` because the first positional argument is `to`. |
| `prefix` | str | `''` | Prepend this string verbatim to each key. Include a separator explicitly, as in `prefix="net."`. |
| `keep_vars` | bool or None | `None` | For tensor output, `None` and `True` keep the original tensors. Explicit `False` calls `detach()` on initialized tensors. |

## Returns and snapshots

The default result is an ordered dictionary. Keys combine the module path with the local name, such as `head.weight`. A shared weight has one entry for every registered path. Nonpersistent buffers, `None` placeholders and training mode flags are excluded.

The compatibility layer retains the defaults of [`jittor.Module.state_dict`](module-state-dict.en.md). In-place parameter updates can change values in a retained mapping. Even with `keep_vars=False`, detached tensors can share storage. Use `v.detach().clone()` on each tensor to keep an independent snapshot. Export hooks may modify the mapping.

## Example prefixing keys and copying weights

Copy the weight before an in-place update. The default mapping reflects the new value and the copy retains the original.

```python
from jittor.compat.shim import activate
activate()
import torch

layer = torch.nn.Linear(2, 1, bias=False, device="cpu")
with torch.no_grad():
    layer.weight.fill_(2.)
live = layer.state_dict(prefix="head.")
assert live["head.weight"] is layer.weight
saved = {k: v.detach().clone() for k, v in live.items()}
assert saved["head.weight"].sync().location() == "cpu"
with torch.no_grad():
    layer.weight.fill_(5.)
assert live["head.weight"].detach().tolist() == [[5., 5.]]
assert saved["head.weight"].tolist() == [[2., 2.]]
print(saved["head.weight"].tolist())
```

```text
[[2.0, 2.0]]
```
