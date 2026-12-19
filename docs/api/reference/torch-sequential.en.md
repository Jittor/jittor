# torch.nn.Sequential

`class torch.nn.Sequential(*args)`

<!-- implementation -->

Chain modules in registration order. On `model(x)` the first module processes x and each subsequent module receives the entire previous return value. This suits a fixed pipeline of linear layers, activations and other modules.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `*args` | modules or ordered mapping | none | Supply module instances in order or a single `collections.OrderedDict` to name them. Omitting all arguments creates an empty container. |

## Inputs and output

`model(x)` returns the last module's result. An empty container returns its input unchanged. Neighboring modules must agree on shapes, dtypes and devices. If one step returns a tuple, the next receives it as a single argument. For unpacking, residual connections or branching, drive a [ModuleList](torch-module-list.en.md) explicitly in a custom module's `forward`.

The compatibility layer uses the native [Sequential](sequential.en.md) implementation and also accepts lists and generators. For portable code, unpack lists with `torch.nn.Sequential(*layers)`. Children default to numeric names such as `0` and `1`. An ordered mapping preserves custom names. A slice reuses the original modules, so changing their weights affects the original model too.

## Example

The first layer subtracts one input from the other. The next clamps negative results to zero. Check the registered weight by name and use a slice to inspect the preactivation values.

```python
from jittor.compat.shim import activate
activate()
import torch

from collections import OrderedDict

model = torch.nn.Sequential(OrderedDict([
    ("difference", torch.nn.Linear(2, 1, bias=False, device="cpu")),
    ("positive", torch.nn.ReLU()),
]))
with torch.no_grad():
    model[0].weight.copy_(torch.tensor([[1., -1.]], device="cpu"))
x = torch.tensor([[5., 2.], [1., 4.]], device="cpu")
y = model(x)
assert y.sync().location() == "cpu" and tuple(y.shape) == (2, 1)
assert "difference.weight" in model.state_dict()
assert model[:1](x).detach().tolist() == [[3.], [-3.]]
assert y.detach().tolist() == [[3.], [0.]]
print(y.detach().tolist())
```
