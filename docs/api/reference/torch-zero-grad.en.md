# torch.optim.Optimizer.zero_grad

`torch.optim.Optimizer.zero_grad(set_to_none=True)`

<!-- implementation -->

Clear accumulated gradients across every parameter group managed by the optimizer. Usually you call this before a new [`backward()`](torch-backward.en.md) pass. To accumulate gradients over several small batches, clear them once before the first batch and call `optimizer.step()` after the last backward pass.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `set_to_none` | bool | `True` | With `True`, set each parameter’s `.grad` to `None`. With `False`, zero existing gradient tensors in place, preserving their identity, shape and dtype. Missing gradients remain `None`. |

## Returns and subsequent updates

Returns `None`. Parameter values, momentum and Adam moment estimates stay unchanged. The optimizer acts only on parameters it manages. Optimizers sharing a parameter see the same `.grad`, so clearing it through one optimizer affects the others.

| Value of `p.grad` after clearing | Effect of calling `step()` without a new gradient |
|---|---|
| `None` | [`SGD`](torch-sgd.en.md), [`Adam`](torch-adam.en.md) and [`AdamW`](torch-adamw.en.md) all skip this parameter. |
| All-zero tensor | The optimizer can still update the parameter. For example, existing momentum or nonzero weight decay can change its value. |

## Example of clearing accumulated gradients

Two backward passes contribute 4 and 3, giving a total gradient of 7. With `set_to_none=False`, a saved reference to the gradient also reads zero. A subsequent call with the default setting clears `p.grad` to `None`. The parameter stays unchanged throughout.

```python
from jittor.compat.shim import activate
activate()
import torch

p = torch.tensor([2.0], device="cpu", requires_grad=True)
optimizer = torch.optim.SGD([p], lr=0.1)
(p * p).sum().backward()
(3 * p).sum().backward()
grad = p.grad
assert grad.sync().location() == "cpu"
assert grad.item() == 7.0
print(grad.item())

optimizer.zero_grad(set_to_none=False)
assert p.grad is grad and grad.item() == 0.0
print(p.grad.item())

result = optimizer.zero_grad()
assert result is None and p.grad is None
assert p.item() == 2.0
print(p.grad)
```

```text
7.0
0.0
None
```
