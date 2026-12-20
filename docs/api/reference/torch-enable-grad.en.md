# torch.enable_grad

`torch.enable_grad(func=None)`

<!-- implementation -->

Temporarily enable gradient recording in the current thread. For example, compute the derivative of a score with respect to its input during a validation loop wrapped in [`torch.no_grad()`](torch-no-grad.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `func` | callable or None | `None` | Omit for `with torch.enable_grad():` or `@torch.enable_grad()`. With the bare decorator `@torch.enable_grad`, Python passes the decorated function as `func`. |

## Return value and scope

Returns a context manager or a wrapped callable. Exiting restores the previous gradient mode. The graph built in the inner scope remains available for [`backward()`](torch-backward.en.md) after exit, even when the outer scope disables recording.

At least one input to a differentiable operation must have `requires_grad=True`. Entering this scope leaves frozen parameters unchanged and cannot recover earlier operations that went unrecorded. To propagate gradients to the original input, recompute from that input inside the scope.

The compatibility layer tracks gradient mode and inference mode separately. Inside inference mode, `torch.is_inference_mode_enabled()` stays true under `enable_grad()`. To leave inference mode as well, use [`torch.inference_mode(False)`](torch-inference-mode.en.md).

## Example — Differentiate a score with respect to its input

Record only the sum of squares and the addition. The previously computed offset acts as a constant, so the gradient is `2 * x`.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([1., 3.], device="cpu", requires_grad=True)
with torch.no_grad():
    offset = x.sum()
    assert not offset.requires_grad
    with torch.enable_grad():
        score = (x * x).sum() + offset
        assert score.requires_grad
    assert not torch.is_grad_enabled()
assert score.sync().location() == "cpu"
assert score.item() == 14.0
score.backward()
assert x.grad.tolist() == [2.0, 6.0]
```
