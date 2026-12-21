# torch.linspace

`torch.linspace(*args, **kwargs)`

<!-- implementation -->

Generate a fixed number of evenly spaced values between two endpoints for interpolation, sample grids or decreasing schedules. For a fixed step and an excluded endpoint, see [`arange`](torch-arange.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Pass `start`, `end` and `steps` in order. Positional scalar tensor endpoints are converted to Python floats. |
| `**kwargs` | Keyword arguments | None supplied | Use the names below for endpoints, point count and construction options. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `start` | Real number or scalar Tensor | Required | First point. |
| `end` | Real number or scalar Tensor | Required | Final point. May be smaller than the start. |
| `steps` | int or scalar integer Tensor | Required | Number of points. Negative counts raise `RuntimeError`. |
| `dtype` | torch.dtype or None | `None` | Ordinary floating-point sequences default to the current floating dtype. The compatibility layer casts after the native calculation. Specifying `torch.float64` cannot restore precision lost in intermediate values. |
| `device` | str, torch.device or None | `None` | Uses the current default device unless overridden. |
| `requires_grad` | bool | `False` | Set to `True` for a new gradient-tracking leaf. Use a floating-point or complex result dtype. |
| `pin_memory` | bool | `False` | Request pinned host memory for a nonempty CPU tensor. In CPU-only mode this can be a compatibility flag with no physical pinning. |

The current adapter discards `out`, `layout`, `memory_format`, and `non_blocking`. Passing `out` leaves that buffer unchanged.

## Returns and point count

Returns a tensor of shape `(steps,)`. With two or more points the spacing is `(end-start)/(steps-1)`. Native [`jittor.linspace`](linspace.en.md) writes the endpoint separately to avoid overshooting it due to rounding.

Zero points give an empty vector. One point gives only the start. The one-point path constructs a tensor directly from the start, so request a floating `dtype` explicitly for an integer start when necessary. The result is an independent leaf with no gradient path to the endpoints.

## Example descending uniformly from one to zero

Five points define four intervals of size 0.25. A single point still starts at one.

```python
from jittor.compat.shim import activate
activate()
import torch

grid = torch.linspace(1., 0., steps=5, dtype=torch.float32, device="cpu")
first = torch.linspace(1., 0., steps=1, device="cpu")
assert grid.sync().location() == "cpu" and tuple(grid.shape) == (5,)
assert grid.tolist() == [1., 0.75, 0.5, 0.25, 0.]
assert first.tolist() == [1.]
print(grid.tolist())
```

```text
[1.0, 0.75, 0.5, 0.25, 0.0]
```
