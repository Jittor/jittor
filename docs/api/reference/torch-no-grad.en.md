# torch.no_grad

`torch.no_grad(func=None)`

<!-- implementation -->

Temporarily disable gradient recording in the current thread. Use this scope to compute metrics or copy parameters during training. Later operations can still differentiate with respect to the original parameters.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `func` | callable or None | `None` | Omit for `with torch.no_grad():` or `@torch.no_grad()`. With the bare decorator `@torch.no_grad`, Python passes the decorated function as `func`. |

## Return value and scope

Returns a context manager or a wrapped callable. Ordinary operations such as multiplication and summation in this scope leave no backward path. Exiting restores the previous gradient mode, even if an exception occurs. For a decorated generator function, each resume enters the scope again.

Existing tensors keep their `requires_grad` flags and accumulated `.grad` values. A view sharing storage may inherit its source's `requires_grad` flag. The flag alone cannot tell you whether the operation that created the view was recorded.

`no_grad()` leaves the module's training state unchanged. Call `model.eval()` separately to disable training behavior such as Dropout during validation. To record gradients for part of the computation, nest [`torch.enable_grad()`](torch-enable-grad.en.md).

## Example — Log a metric and continue training

Compute the sum of squares twice from the same input. The first result serves as a metric. The second gives the gradient `2 * x`.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([2., -3.], device="cpu", requires_grad=True)
with torch.no_grad():
    metric = (x * x).sum()
    assert not torch.is_grad_enabled()
    assert not metric.requires_grad
assert metric.sync().location() == "cpu"
assert metric.item() == 13.0
assert x.requires_grad and torch.is_grad_enabled()

loss = (x * x).sum()
loss.backward()
assert x.grad.tolist() == [4.0, -6.0]
```
