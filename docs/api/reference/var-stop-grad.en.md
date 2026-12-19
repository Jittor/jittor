# jittor.Var.stop_grad

`jittor.Var.stop_grad()`

<!-- implementation -->

Freeze this tensor. Its value still participates in the forward pass, and backpropagation stops here. Freeze selected model parameters before the forward pass to keep training the others.

## Parameters

This method takes no arguments.

## Returns and side effects

Returns the same `jt.Var` object. Now `x.is_stop_grad()` is `True` and `x.requires_grad` is `False`. A Python reference such as `alias = x` sees the same change. The value, shape, dtype and storage stay unchanged. No host readback is required.

A frozen tensor can still affect other gradients. For example, in `y = x * w`, the derivative of `y` with respect to `x` is still `w` when `w` is frozen. Native [`Optimizer.step`](optimizer-step.en.md) skips frozen parameters during updates. Freezing controls differentiation. Explicit assignments can still modify the parameter.

## Choosing what to freeze

- To use `x` as a constant in just one branch, call [`x.detach()`](var-detach.en.md) followed by `.stop_grad()`. The original object keeps its gradient path.
- To disable gradient recording for a block of operations, use `with jt.no_grad():`. Freezing an input does not automatically freeze all downstream floating-point results.
- To resume training a frozen floating-point parameter, call [`x.start_grad()`](var-start-grad.en.md) before the next forward pass. This creates a new starting point for differentiation. It cannot restore a severed history.

## Example

Freeze the weight `w = 2` and update only the bias `b`. For an input of 3 and a bias of 1, the output is 7. The gradient of the squared loss with respect to the bias is 14. With a learning rate of 0.25, the new bias is `1 - 0.25 * 14 = -2.5`.

```python
import jittor as jt

jt.flags.use_cuda = 0
w = jt.array([2.0])
b = jt.array([1.0])
opt = jt.optim.Optimizer([w, b], lr=0.25)
frozen = w.stop_grad()
assert frozen is w
assert w.is_stop_grad() and not w.requires_grad
y = 3 * w + b
opt.step((y * y).sum())
assert b.sync().location() == "cpu"
assert w.item() == 2.0 and b.item() == -2.5
print(w.item(), b.item())
```

```text
2.0 -2.5
```
