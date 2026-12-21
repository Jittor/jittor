# torch.optim.SGD

`class torch.optim.SGD(params, lr=0.001, momentum=0, dampening=0, weight_decay=0, nesterov=False, **kwargs)`

<!-- implementation -->

Perform stochastic gradient descent. By default each step subtracts `lr * grad` from a parameter. Enable momentum to carry information from earlier gradients into the current update.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `params` | Iterable of tensors or parameter group dictionaries | Required | Pass `model.parameters()`, `[p]` or a nonempty list of groups. Each group lists its parameters under `"params"` and can override options such as `"lr"`. A parameter may belong to only one group. |
| `lr` | float | `0.001` | Learning rate. Scales the distance moved along the update direction. |
| `momentum` | float | `0` | Fraction of the previous velocity to retain. Zero uses the current gradient directly. |
| `dampening` | float | `0` | Starting with the second momentum update, scale the new gradient contribution by `1 - dampening`. Has no effect without momentum. |
| `weight_decay` | float | `0` | L2 penalty coefficient. Add `weight_decay * p` to the gradient before computing momentum. |
| `nesterov` | bool | `False` | Enable Nesterov momentum. Use positive `momentum` and zero `dampening`. Has no effect with zero momentum. |
| `**kwargs` | Keyword arguments | None | Only the additional options below are accepted. |

## Additional keyword options

| Name | Type | Default | Description |
|---|---|---|---|
| `maximize` | bool | `False` | Maximize the objective by negating the gradient before adding weight decay. |
| `foreach` | bool or None | `None` | Control selection of a multi-tensor update. Setting this to `False` uses individual updates unless fusion is explicitly enabled. |
| `fused` | bool or None | `None` | Request or disable a fused update. Availability depends on the backend, dtype and update options. Setting both this and `foreach` to `True` raises `RuntimeError`. |

The compatibility layer raises `TypeError` for the `differentiable` keyword even when its value is `False`.

## Returns and update rule

Construction returns an `SGD` optimizer. After [`backward()`](torch-backward.en.md), `optimizer.step()` updates trainable parameters with gradients, preserves their shapes and returns `None`. Gradients remain available until you call [`zero_grad()`](torch-zero-grad.en.md).

Let `g` be the gradient after adjusting the sign and adding weight decay. With momentum enabled, each parameter starts with `v = g` the first time it receives a gradient. Later updates use `v = momentum * v + (1 - dampening) * g`. Ordinary momentum uses `v` as the update direction. Nesterov uses `g + momentum * v`.

## Example with two momentum updates

Minimize `p²` starting at 2. The first gradient is 4, so the first step leaves `p = 1`. The next gradient falls to 2, but the velocity is still `0.5 * 4 + 2 = 4`, so the second step subtracts another 1.

```python
from jittor.compat.shim import activate
activate()
import torch

p = torch.tensor([2.0], device="cpu", requires_grad=True)
optimizer = torch.optim.SGD([p], lr=0.25, momentum=0.5)
values = []
for _ in range(2):
    optimizer.zero_grad()
    (p * p).sum().backward()
    optimizer.step()
    assert p.sync().location() == "cpu"
    values.append(p.item())

assert values == [1.0, 0.0]
print(values)
```

```text
[1.0, 0.0]
```
