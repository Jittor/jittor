# torch.nn.Module.parameters

`torch.nn.Module.parameters(recurse=True)`

<!-- implementation -->

Get the module's parameters for an optimizer or model size calculation. To select parameters by name, use [`named_parameters`](torch-module-named-parameters.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `recurse` | bool | `True` | Include all descendants by default. Set to `False` to include only parameters owned directly by this module. |

## Returns and traversal

Returns an iterable, indexable collection supporting both `next(model.parameters())` and `len(model.parameters())`. Calling `next` directly advances the collection's cursor. To repeat a complete traversal, call the method again or save `list(model.parameters())` first. A module without parameters gives an empty collection.

- Each object appears once, even if two layers share a weight. These are the model's parameter objects. Changing one affects subsequent computation.
- Frozen parameters remain visible. Count trainable elements with `sum(p.numel() for p in model.parameters() if p.requires_grad)`.
- Buffers added through [`register_buffer`](torch-module-register-buffer.en.md) are excluded. Use [`state_dict`](torch-module-state-dict.en.md) to collect parameters and persistent buffers.

## Example counting parameters and elements

The linear layer has a two-element weight and a one-element bias. Both objects remain visible after freezing the bias.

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
