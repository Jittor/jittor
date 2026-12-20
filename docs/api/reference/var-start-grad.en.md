# jittor.Var.start_grad

`jittor.Var.start_grad()`

<!-- implementation -->

Track gradients of subsequent operations starting from the tensor’s current value. To unfreeze a parameter, call this method before the next forward pass.

## Parameters

This method takes no arguments.

## Returns and side effects

Returns the same `jt.Var` object with its value, shape and dtype unchanged. For floating-point or complex tensors, this sets `x.requires_grad` to `True` and `x.is_stop_grad()` to `False`. Integer and Boolean tensors cannot track gradients and calling this method on them emits a warning. Convert the data to floating point first if you need a continuous variable.

The method makes the original object refer to a new starting point for differentiation that shares the current storage. No host copy is required. If you previously assigned `alias = x`, both names still refer to the same object.

## Enable gradients before the forward pass

Calling `start_grad()` cannot recover history cut by [`stop_grad()`](var-stop-grad.en.md). An existing loss will not gain a connection to the new starting point. After unfreezing a parameter, recompute the loss before calling [`jt.grad`](grad.en.md) or the optimizer.

Even on a tensor that already tracks gradients, this method creates a fresh starting point. If you need gradients all the way back to the input, leave the intermediate tensor’s existing path intact. To keep that path and also differentiate independently from the same value, use the new object returned by [`x.detach()`](var-detach.en.md).

## Example

Create a frozen bias `b` from input `x`. After unfreezing it, compute `y = x + b`. Although the bias was initialized from `2 * x`, the partial derivatives with respect to `x` and `b` are now both 1.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([3.0])
b = (2 * x).stop_grad()
assert b.is_stop_grad()
active = b.start_grad()
assert active is b and b.requires_grad
assert not b.is_stop_grad()
y = x + b
dx, db = jt.grad(y.sum(), [x, b])
assert y.sync().location() == "cpu"
assert y.item() == 9.0
assert dx.item() == db.item() == 1.0
print(y.item(), dx.item(), db.item())
```

```text
9.0 1.0 1.0
```
