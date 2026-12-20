# torch.inference_mode

`torch.inference_mode(mode=True)`

<!-- implementation -->

Switch inference mode and gradient recording together in the current thread. Use this for predictions that only need a forward pass. Call `model.eval()` separately for layers that depend on training state, such as Dropout and BatchNorm.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `mode` | bool or callable | `True` | `True` enables inference mode and disables gradient recording. Passing `False` temporarily leaves inference mode and enables recording. The bare decorator `@torch.inference_mode` receives the function here and applies `True`. |

## Return value and nesting

Returns a context manager or a wrapped callable. Use `@torch.inference_mode()` to decorate an entire prediction function. Exiting restores both previous settings, even if the function raises an exception.

The compatibility layer tracks inference and gradient flags separately. Starting from ordinary training mode gives the following results.

| Scope | `torch.is_inference_mode_enabled()` | `torch.is_grad_enabled()` |
|---|---|---|
| [`torch.no_grad()`](torch-no-grad.en.md) | `False` | `False` |
| `torch.inference_mode()` | `True` | `False` |
| [`torch.enable_grad()`](torch-enable-grad.en.md) inside inference mode | `True` | `True` |
| `torch.inference_mode(False)` inside inference mode | `False` | `True` |

Even inside a plain `no_grad()` block, `inference_mode(False)` enables recording. This affects only subsequent operations. To compute derivatives, start again from an input that requires gradients.

## Example — Temporarily restore gradient recording during prediction

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([3.], device="cpu", requires_grad=True)
with torch.inference_mode():
    prediction = x * x
    assert torch.is_inference_mode_enabled()
    assert not prediction.requires_grad
    with torch.inference_mode(False):
        assert not torch.is_inference_mode_enabled()
        assert torch.is_grad_enabled()
        score = (x * x).sum()
    assert torch.is_inference_mode_enabled()
    assert not torch.is_grad_enabled()
assert not torch.is_inference_mode_enabled()
assert prediction.sync().location() == "cpu"
assert prediction.item() == 9.0
score.backward()
assert x.grad.item() == 6.0
```
