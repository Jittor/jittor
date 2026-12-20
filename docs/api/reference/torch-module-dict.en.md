# torch.nn.ModuleDict

`class torch.nn.ModuleDict(modules=None)`

<!-- implementation -->

Register child modules under string names. If several tasks share input features but require different prediction heads, choose the module by task name. Assign the container to a parent module attribute to include its children in parameter traversal and checkpoints.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `modules` | mapping, sequence of pairs or None | `None` | Initial modules with string names as keys and module instances as values. Omitting this argument creates an empty container. |

## Access and updates

Call a selected child with `heads[name](x)`. The child determines the return value and the expected input shape and dtype. The container itself has no combined forward operation for its branches. For selection by position, see [ModuleList](torch-module-list.en.md).

- `heads[name] = layer` registers or replaces one module. Use `update` to add multiple entries. Replacing an existing key preserves its position.
- Iteration yields names. The views returned by `keys()`, `values()` and `items()` reflect later updates. Remove a child with `del heads[name]` or use `pop(name)` to remove and return an existing child.
- Native `jittor.nn` currently has no class of this name. The Torch compatibility layer stores children as module attributes. Choose nonempty names without periods and avoid existing attributes such as `items` and `training`. Looking up a missing ordinary key raises `KeyError`.

## Example

Register two branches for the same input. A previously obtained keys view reflects the new branch. Selecting the linear layer by name produces one score.

```python
from jittor.compat.shim import activate
activate()
import torch

heads = torch.nn.ModuleDict({"features": torch.nn.Identity()})
names = heads.keys()
heads["score"] = torch.nn.Linear(2, 1, bias=False, device="cpu")
with torch.no_grad():
    heads["score"].weight.copy_(torch.tensor([[2., -1.]], device="cpu"))
x = torch.tensor([[5., 3.]], device="cpu")
y = heads["score"](x)
assert y.sync().location() == "cpu" and y.item() == 7.
assert list(names) == ["features", "score"]
assert heads["features"](x).tolist() == [[5., 3.]]
assert "score.weight" in heads.state_dict()
print(list(names), y.item())
```
