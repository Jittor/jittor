# torch.nn.ModuleList

`class torch.nn.ModuleList(*args)`

<!-- implementation -->

Store child modules by position so a parent model can discover their parameters and buffers. This suits repeated blocks, parallel prediction heads or conditional layer selection. Assign the container to a parent module attribute to include its children in checkpoints and training-mode changes.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `*args` | modules or iterable of modules | none | Usually one list or generator of modules. With no arguments the container starts empty. Add modules with `append`, `extend` or `insert`. |

## Access and registration

`layers[i]` returns module i and accepts negative indices. Iteration yields the modules in stored order. Numeric indices also name parameters, so the first layer's weight can appear as `0.weight` in `state_dict()`. Inserting or deleting modules can renumber later layers. Keep the structure aligned when loading a checkpoint.

Both this compatibility layer and native Jittor use [Sequential](sequential.en.md) to implement `ModuleList`. Calling the container here can run its children in sequence. For portable Torch code, retrieve and call the modules explicitly. Use [torch.nn.Sequential](torch-sequential.en.md) for a fixed chain.

The expression `[layer] * 3` shares one set of parameters. To obtain three independent layers, construct each inside a loop.

## Example

Two linear layers read the same feature pair independently and compute its sum and difference. Both outputs have one column, so the first output cannot feed the second layer's two-column input directly.

```python
from jittor.compat.shim import activate
activate()
import torch

heads = torch.nn.ModuleList([
    torch.nn.Linear(2, 1, bias=False, device="cpu") for _ in range(2)
])
with torch.no_grad():
    heads[0].weight.copy_(torch.tensor([[1., 1.]], device="cpu"))
    heads[1].weight.copy_(torch.tensor([[1., -1.]], device="cpu"))
x = torch.tensor([[5., 2.]], device="cpu")
outputs = [head(x) for head in heads]
assert all(y.sync().location() == "cpu" for y in outputs)
assert [y.item() for y in outputs] == [7., 3.]
assert set(heads.state_dict()) == {"0.weight", "1.weight"}
print([y.item() for y in outputs])
```
