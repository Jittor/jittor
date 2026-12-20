# torch.nn.Module.modules

`torch.nn.Module.modules() -> List`

<!-- implementation -->

List the current module and its descendants in depth-first order. Use this traversal to count a particular type of layer, inspect modes or configure layer attributes.

## Parameters

Takes no arguments. Use `children()` for direct children alone. For module paths or repeated references, see [`named_modules`](torch-module-named-modules.en.md).

## Returns and traversal order

The compatibility layer uses the native [`jittor.Module.modules`](module-modules.en.md) implementation and returns a Python list. Its first item is the caller itself, followed by each child subtree in turn. The list supports indexing and `len`. For `next`, first obtain an iterator with `iter(model.modules())`.

- Shared modules appear once, at their first occurrence. Separate layers with identical weights each appear.
- The list references the actual module objects. Call `modules()` again after replacing a child to inspect the new structure.
- Parameters and buffers are tensors and have no separate entries in this list. To count parameters, use [`parameters`](torch-module-parameters.en.md).

## Example counting a reused linear layer

Two attributes refer to the same linear layer. The traversal contains the root, the inner container and one linear layer.

```python
from jittor.compat.shim import activate
activate()
import torch

root = torch.nn.Module()
root.block = torch.nn.Module()
root.block.proj = torch.nn.Linear(2, 1, device="cpu")
root.shared = root.block.proj
layers = root.modules()
assert isinstance(layers, list) and len(layers) == 3
assert layers[0] is root and layers[1] is root.block
assert layers[2] is root.shared
assert layers[2].weight.numel() == 2
print(len(layers), layers[2].weight.numel())
```

```text
3 2
```
