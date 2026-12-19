# torch.Tensor.backward

`torch.Tensor.backward(gradient=None, retain_graph=None, create_graph=False, inputs=None)`

<!-- implementation -->

Differentiate from the current tensor and add the results to the targets' `.grad` fields. In a training step, call `optimizer.zero_grad()` to clear previous gradients, compute the loss, call `loss.backward()`, then update parameters with `optimizer.step()`. To get gradient values while leaving `.grad` untouched, use `torch.autograd.grad`.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `gradient` | Tensor or None | `None` | Gradient of the loss with respect to this output. For a real output containing one element, omission implies 1. Multiple elements or a complex output require an explicit tensor. Prefer the exact output shape. |
| `retain_graph` | bool or None | `None` | Keep the forward graph for another backward pass. Defaults to the value of `create_graph`. For losses sharing part of a forward computation, set this to `True` on all but the final backward pass. |
| `create_graph` | bool | `False` | Record gradient computation to allow higher derivatives through differentiable gradients. This uses additional memory. |
| `inputs` | Tensor, sequence of Tensors or None | `None` | Restrict accumulation to selected targets, for example `inputs=(x,)`. A sequence must be nonempty and every target must require gradients. By default, targets include reachable trainable leaves and intermediates marked with `retain_grad()`. |

## Return value and shapes

Returns `None`. Read each target's gradient from `x.grad`, which has the same shape and dtype as `x`. A target with no differentiable path to the output receives no new gradient. If its gradient was `None`, it stays `None`. The call accumulates gradients and leaves parameter values unchanged.

For a real output `y` and a constant tensor `v` supplied as `gradient`, `y.backward(v)` computes the same input gradients as `(y * v).sum().backward()`. Each entry of `v` weights an output's contribution. For equal weights, choose `y.sum().backward()` or `y.mean().backward()` according to your objective.

## Example with weighted outputs and gradient accumulation

Create two differentiable inputs with [`torch.tensor`](torch-tensor.en.md) and accumulate gradients only for `x`. The first gradient is `2 * x * v`. A fresh forward computation adds 1 to each component in the second pass, so the first graph can be released.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([2.0, 3.0], device="cpu", requires_grad=True)
b = torch.tensor([1.0, 1.0], device="cpu", requires_grad=True)
v = torch.tensor([0.5, -1.0], device="cpu")
y = x * x + b
result = y.backward(gradient=v, inputs=(x,))
assert result is None and b.grad is None
assert x.grad.sync().location() == "cpu"
assert x.grad.tolist() == [2.0, -6.0]
print(x.grad.tolist())

x.sum().backward()
assert x.grad.tolist() == [3.0, -5.0]
print(x.grad.tolist())
```

```text
[2.0, -6.0]
[3.0, -5.0]
```

## Common pitfalls

- If the output does not require gradients, check whether the inputs require gradients, whether the forward pass ran under `torch.no_grad()`, and whether you called `detach()` or rebuilt the output with `torch.tensor(y)`.
- The compatibility layer tries to broadcast a mismatched `gradient` to the output shape, then casts it to the output dtype. An incompatible shape raises `RuntimeError`. A Python number raises `TypeError`. Real outputs require real gradients and complex outputs require complex gradients.
- `retain_graph=True` preserves the forward graph. Calling `y.retain_grad()` saves gradients on an intermediate result `y`. To clear an independent leaf's gradient for the next iteration, assign `x.grad = None`. An optimizer's `zero_grad()` only clears gradients for the parameters it manages.
