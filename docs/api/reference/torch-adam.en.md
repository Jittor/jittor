# torch.optim.Adam

`class torch.optim.Adam(params, lr=0.001, *args, **kwargs)`

<!-- implementation -->

Use exponential moving averages of gradients and squared gradients to scale each element’s update. By default any weight decay contributes an L2 penalty to the gradient. For weight decay independent of the gradient statistics, see [`AdamW`](torch-adamw.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `params` | Iterable of tensors or parameter group dictionaries | Required | Pass `model.parameters()`, `[p]` or a nonempty list of groups. Each group lists its parameters under `"params"` and can override settings such as learning rate and weight decay. A parameter may belong to only one group. |
| `lr` | float | `0.001` | Learning rate. Scales the normalized update. |
| `*args` | Positional arguments | None | Accepts up to three values after `lr` in the order `betas`, `eps`, `weight_decay`. |
| `**kwargs` | Keyword arguments | None | Supply those three arguments by name or pass the additional options below. Supplying an argument twice raises `TypeError`. |

## Positional arguments and keyword options

The first three options can be passed in the order shown. All remaining options require keywords. This interface takes `betas` before `eps`, reversing their order in the native Jittor optimizer.

| Name | Type | Default | Description |
|---|---|---|---|
| `betas` | (float, float) | `(0.9, 0.999)` | Fractions of the previous first and second moments to retain, respectively. Use values in `[0, 1)`. |
| `eps` | float | `1e-8` | Positive constant added to the square root of the bias-corrected second moment to avoid division by zero. |
| `weight_decay` | float | `0` | By default add `weight_decay * p` to the gradient before computing both moments. |
| `decoupled_weight_decay` | bool | `False` | Set to `True` to multiply the parameter separately by `1 - lr * weight_decay`. Decay still requires a nonzero coefficient. |
| `maximize` | bool | `False` | Negate the objective gradient to maximize the objective. FSDP parameters do not support `True`. |
| `foreach` | bool or None | `None` | Control selection of a multi-tensor update. Setting this to `False` disables that path unless fusion is explicitly enabled. |
| `fused` | bool or None | `None` | Request or disable a fused update. Availability depends on the backend, dtype and update options. |
| `amsgrad` | bool | `False` | AMSGrad is unsupported. Passing `True` raises `NotImplementedError`. |
| `capturable` | bool | `False` | Enabling graph capture through this option is unsupported. Passing `True` raises `NotImplementedError`. |
| `differentiable` | bool | `False` | Differentiation through the update is unsupported. Passing `True` raises `NotImplementedError`. |

## Returns and optimizer state

Construction returns an `Adam` optimizer. After [`backward()`](torch-backward.en.md), `optimizer.step()` updates trainable parameters with gradients, preserves their shapes and returns `None`. Each parameter has its own step count. When `p.grad is None`, its count and moments stay unchanged.

For real parameters, let `m_hat` and `v_hat` be the bias-corrected first and second moments. Each step subtracts `lr * m_hat / (sqrt(v_hat) + eps)`. In `optimizer.state[p]`, `exp_avg` and `exp_avg_sq` hold the two moments before correction, each with the shape of `p`. Calling [`zero_grad()`](torch-zero-grad.en.md) clears gradients and preserves these statistics.

## Example with gradients of different magnitudes

Minimize the sum of squares of two elements. The initial gradient is `[2, -6]`. After bias correction on the first step, `m_hat` equals the gradient and `v_hat` equals its square. Both elements therefore move about `0.25` toward zero.

```python
from jittor.compat.shim import activate
activate()
import torch

p = torch.tensor([1.0, -3.0], device="cpu", requires_grad=True)
optimizer = torch.optim.Adam([p], lr=0.25)
optimizer.zero_grad()
(p * p).sum().backward()
assert p.grad.tolist() == [2.0, -6.0]
optimizer.step()

assert p.sync().location() == "cpu"
values = p.detach().tolist()
assert abs(values[0] - 0.75) < 1e-6
assert abs(values[1] + 2.75) < 1e-6
print([round(v, 2) for v in values])
```

```text
[0.75, -2.75]
```
