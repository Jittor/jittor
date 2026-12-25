# torch.Tensor.requires_grad_

`torch.Tensor.requires_grad_(v=True)`

<!-- implementation -->

Change gradient tracking in place. To differentiate with respect to an input sample, call `x.requires_grad_()` on a floating-point input before the forward pass. To freeze a leaf parameter, call `p.requires_grad_(False)`.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `v` | bool | `True` | Whether to track gradients for this tensor in subsequent computations. The current compatibility layer names the argument `v`. Passing the Boolean positionally is recommended. |

## Return value and gradient tracking

Returns the same tensor. Shape, values, dtype and device stay unchanged. Gradients are meaningful only for floating-point and complex tensors. Convert integer data to floating point first with [to](torch-tensor-to.en.md).

In normal gradient mode, new operations record the tracking state at the time they run. Enabling tracking cannot recover operations performed while it was disabled. This call neither computes gradients nor clears an existing `.grad`. Set `x.grad = None` explicitly to clear previous gradients.

Calling `requires_grad_(False)` on a non-leaf tensor that tracks gradients raises an error. Use `y.detach().requires_grad_()` to start a separate gradient path from an intermediate value. To inspect intermediate gradients while preserving the original path, use [retain_grad](torch-tensor-retain-grad.en.md).

## Example

Enable tracking on an ordinary input and differentiate the sum of squares. Disable tracking and inspect the next product.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([2., -3.], device="cpu")
tracked = x.requires_grad_()
assert tracked is x
assert x.requires_grad and x.is_leaf
(x * x).sum().backward()
assert x.grad.sync().location() == "cpu"
assert x.grad.tolist() == [4., -6.]
x.requires_grad_(False)
y = x * 2
assert not y.requires_grad and y.tolist() == [4., -6.]
print(y.tolist())
```
