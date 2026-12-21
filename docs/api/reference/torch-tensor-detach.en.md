# torch.Tensor.detach

`torch.Tensor.detach()`

<!-- implementation -->

Start an independent branch from the current values and stop gradients along that branch from reaching the original computation. For example, detach model-generated targets so that only the prediction branch contributes gradients.

## Parameters

No arguments.

## Return value and storage

`x.detach()` returns a new leaf tensor with the same shape, dtype and device as `x`. In Torch compatibility mode the result has `requires_grad=False` and `grad_fn=None`. The original tensor keeps its gradient settings.

The result shares storage with the original tensor. In-place changes through one can affect the other and may invalidate values needed for backward. Use `x.detach().clone()` for an independently editable copy. Calling [clone](torch-tensor-clone.en.md) alone preserves the gradient path.

To start differentiating from the current values, call [requires_grad_](torch-tensor-requires-grad.en.md) on the detached tensor. New gradients accumulate on this leaf while the earlier history stays disconnected.

If you will immediately overwrite the original through another detached view, first finish the snapshot with `x.detach().clone().sync()`. A pending copy can otherwise observe the new values in the current compatibility layer. See [the snapshot example](../../tutorials/gradient_branches.en.md).

## Example

Sum `x * x.detach()`. The second factor has the same values as x but acts as a constant during differentiation, so the gradient equals x.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([2., 3.], device="cpu", requires_grad=True)
target = x.detach()
assert target.sync().location() == "cpu"
assert target.is_leaf and not target.requires_grad and target.grad_fn is None
assert target.data_ptr() == x.data_ptr()
loss = (x * target).sum()
loss.backward()
assert loss.item() == 13.0
assert x.grad.tolist() == [2., 3.]
assert target.grad is None
print(loss.item(), x.grad.tolist())
```
