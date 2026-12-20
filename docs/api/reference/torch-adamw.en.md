# torch.optim.AdamW

`class torch.optim.AdamW(params, lr=0.001, *args, **kwargs)`

<!-- implementation -->

Apply Adam updates with separate weight decay. By default each step multiplies the parameter by `1 - lr * weight_decay` before subtracting the adaptive update. The decay term stays out of the first and second moments of the gradient.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `params` | Iterable of tensors or parameter group dictionaries | Required | Pass `model.parameters()`, `[p]` or a nonempty list of groups. Each group lists its parameters under `"params"` and can override settings such as learning rate and weight decay. A parameter may belong to only one group. |
| `lr` | float | `0.001` | Learning rate. Scales both the decay and the adaptive update. |
| `*args` | Positional arguments | None | Accepts up to three values after `lr` in the order `betas`, `eps`, `weight_decay`. |
| `**kwargs` | Keyword arguments | None | Supply those three arguments by name or pass the additional options below. Supplying an argument twice raises `TypeError`. |

## Positional arguments and keyword options

The first three options can be passed in the order shown. All remaining options require keywords. This interface takes `betas` before `eps`, reversing their order in the native Jittor optimizer.

| Name | Type | Default | Description |
|---|---|---|---|
| `betas` | (float, float) | `(0.9, 0.999)` | Fractions of the previous first and second moments to retain, respectively. Use values in `[0, 1)`. |
| `eps` | float | `1e-8` | Positive constant added to the square root of the bias-corrected second moment to avoid division by zero. |
| `weight_decay` | float | `0.01` | Coefficient for separate weight decay. Set to `0` to turn off decay. |
| `decoupled_weight_decay` | bool | `True` | Set to `False` to include decay in the gradient as in [`Adam`](torch-adam.en.md). |
| `maximize` | bool | `False` | Negate the objective gradient to maximize the objective. FSDP parameters do not support `True`. |
| `foreach` | bool or None | `None` | Control selection of a multi-tensor update. Setting this to `False` disables that path unless fusion is explicitly enabled. |
| `fused` | bool or None | `None` | Request or disable a fused update. Availability depends on the backend, dtype and update options. |
| `amsgrad` | bool | `False` | AMSGrad is unsupported. Passing `True` raises `NotImplementedError`. |
| `capturable` | bool | `False` | Enabling graph capture through this option is unsupported. Passing `True` raises `NotImplementedError`. |
| `differentiable` | bool | `False` | Differentiation through the update is unsupported. Passing `True` raises `NotImplementedError`. |

## Returns and optimizer state

Construction returns an `AdamW` optimizer. After [`backward()`](torch-backward.en.md), `optimizer.step()` updates trainable parameters with gradients, preserves their shapes and returns `None`. Each parameter has its own step count. When `p.grad is None`, the optimizer skips both decay and the adaptive update for that parameter.

Weights and biases can use different decay coefficients. For example, `[{"params": [weight]}, {"params": [bias], "weight_decay": 0.0}]` applies the default decay to the weight and only the adaptive update to the bias.

## Example with zero and missing gradients

On the first step, `p` receives a zero gradient. Its moments are both zero, so only decay changes its value. The loss does not depend on `q`, so its gradient is `None` and its value stays unchanged. A decay coefficient of `0.5` makes the effect easy to see.

```python
from jittor.compat.shim import activate
activate()
import torch

p = torch.tensor([2.0], device="cpu", requires_grad=True)
q = torch.tensor([2.0], device="cpu", requires_grad=True)
optimizer = torch.optim.AdamW([p, q], lr=0.25, weight_decay=0.5)
optimizer.zero_grad()
(p * 0).sum().backward()
assert p.grad.item() == 0.0 and q.grad is None
optimizer.step()

assert p.sync().location() == "cpu"
assert p.item() == 1.75 and q.item() == 2.0
print(p.item(), q.item())
```

```text
1.75 2.0
```
