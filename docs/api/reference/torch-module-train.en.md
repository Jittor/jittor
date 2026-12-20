# torch.nn.Module.train

`torch.nn.Module.train(mode=True)`

<!-- implementation -->

Set training mode on this module and its descendants. Call `model.train()` when resuming training after validation. Layers that depend on the mode use training behavior on subsequent forward passes.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `mode` | bool | `True` | Use `True` for training and `False` for evaluation. The compatibility layer applies `bool(mode)`, so pass a boolean directly. The nonempty string `"False"` evaluates to true. |

## Returns and mode propagation

Returns the module itself. Read `model.training` to inspect its mode. The compatibility layer calls `train(mode)` on direct children, which recurse into their descendants. An override in a custom layer should usually call `super().train(mode)` to update itself and its children.

Changing modes leaves frozen parameters frozen and preserves accumulated gradients. For evaluation, see [`eval`](torch-module-eval.en.md). If particular layers need their own mode, set those layers individually after switching the whole model.

## Example resuming training with a frozen weight

Put the parent and its two children in evaluation mode and then restore training. The frozen weight still has gradients disabled.

```python
from jittor.compat.shim import activate
activate()
import torch

model = torch.nn.Module()
model.head = torch.nn.Linear(2, 1, device="cpu")
model.drop = torch.nn.Dropout(p=0.5)
model.head.weight.requires_grad_(False)
assert model.train(False) is model
assert not any(m.training for m in model.modules())
assert model.train() is model
assert all(m.training for m in model.modules())
assert not model.head.weight.requires_grad
print(model.training, model.drop.training, model.head.weight.requires_grad)
```

```text
True True False
```
