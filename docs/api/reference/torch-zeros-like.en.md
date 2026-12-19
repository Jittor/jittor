# torch.zeros_like

`torch.zeros_like(*args, **kwargs)`

<!-- implementation -->

Create zeros with the shape of an existing tensor, for example to initialize an accumulator or a bias. This avoids specifying every dimension when batch shapes vary.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Pass the reference as the first positional argument, as in `zeros_like(x)`. |
| `**kwargs` | Keyword arguments | None supplied | Supply construction options by name. The underlying [`jittor.zeros_like`](zeros-like.en.md) names the reference `x`. The current wrapper does not accept `input=`. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | Tensor | Required | Supplies shape and default dtype. The element values are neither read nor copied. |
| `dtype` | torch.dtype or None | `None` | Defaults to `x.dtype` even for explicit `None`. A floating dtype lets you create a floating-point accumulator for integer samples. |
| `device` | str, torch.device or None | `None` | Follows the positional reference tensor unless overridden. |
| `requires_grad` | bool | `False` | Set to `True` for a new gradient-tracking leaf. Use a floating-point or complex result dtype. |
| `pin_memory` | bool | `False` | Request pinned host memory for a nonempty CPU tensor. In CPU-only mode this can be a compatibility flag with no physical pinning. |

The current adapter discards `out`, `layout`, `memory_format`, and `non_blocking`. Passing `out` leaves that buffer unchanged.

## Returns and gradients

Returns an independent leaf tensor of shape `x.shape`. Boolean output contains `False`. The result defaults to gradients disabled even when the reference requires them. Set `requires_grad=True` to train the new tensor independently. Using it in a loss creates no gradient path back to `x` through construction.

Use `torch.zeros_like(x, dtype=torch.bool)` for an initially false mask. To clear an existing tensor itself, call `x.zero_()` where in-place operations are allowed.

## Example initializing an independent bias

The loss uses only the new bias. Backpropagation gives it a gradient and leaves the source gradient unset.

```python
from jittor.compat.shim import activate
activate()
import torch

source = torch.tensor([2., 4., 6.], device="cpu", requires_grad=True)
bias = torch.zeros_like(source, requires_grad=True)
assert bias.sync().location() == "cpu" and bias.is_leaf
assert bias.detach().tolist() == [0., 0., 0.]
(bias * 2).sum().backward()
assert bias.grad.tolist() == [2., 2., 2.]
assert source.grad is None
print(bias.grad.tolist())
```

```text
[2.0, 2.0, 2.0]
```
