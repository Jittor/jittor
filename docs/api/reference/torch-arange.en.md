# torch.arange

`torch.arange(*args, **kwargs)`

<!-- implementation -->

Build a one-dimensional sequence with a fixed step. The interval includes the start and excludes the end. For a fixed point count including both endpoints, use [`linspace`](torch-linspace.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Use `arange(end)`, `arange(start, end)` or `arange(start, end, step)`. |
| `**kwargs` | Keyword arguments | None supplied | Supply bounds, step and construction options by the names below. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `start` | Number or scalar Tensor | `0` | First value. A single positional argument gives the end and implies a start of zero. |
| `end` | Number or scalar Tensor | Required | Exclusive endpoint. |
| `step` | Number or scalar Tensor | `1` | Nonzero increment. Use a positive value to ascend and a negative value to descend. |
| `dtype` | torch.dtype or None | `None` | Integer bounds and step default to `torch.int64`. Any floating bound or step selects `torch.get_default_dtype()`. Explicit `None` also enables inference. |
| `device` | str, torch.device or None | `None` | An explicit device takes priority. Otherwise the first tensor in the first two positional arguments selects CPU or CUDA. With Python numbers the frontend default applies. |
| `requires_grad` | bool | `False` | Set to `True` for a new gradient-tracking leaf. Use a floating-point or complex result dtype. |
| `pin_memory` | bool | `False` | Request pinned host memory for a nonempty CPU tensor. In CPU-only mode this can be a compatibility flag with no physical pinning. |

The current adapter discards `out`, `layout`, `memory_format`, and `non_blocking`. Passing `out` leaves that buffer unchanged.

## Returns and boundaries

Returns a new one-dimensional tensor. With a correctly directed step, entry `i` equals `start + i * step` and the mathematical length is `ceil((end-start)/step)`. Equal bounds give an empty tensor. Check the step sign before calling because execution paths can handle inconsistent directions differently.

Floating-point steps are subject to rounding, especially near the endpoint. Build indices in integer arithmetic when an exact count matters. Native [`jittor.arange`](arange.en.md) reads scalar tensor arguments as numbers, so the result has no gradient path to the bounds or step.

## Example with descending indices and sample times

The first sequence descends by two, excluding index 1. The second advances in quarter-second steps and excludes the one-second endpoint.

```python
from jittor.compat.shim import activate
activate()
import torch

indices = torch.arange(7, 1, -2, device="cpu")
times = torch.arange(0, 1, 0.25, device="cpu")
assert indices.sync().location() == times.sync().location() == "cpu"
assert indices.dtype == torch.int64 and indices.tolist() == [7, 5, 3]
assert times.dtype == torch.get_default_dtype()
assert times.tolist() == [0., 0.25, 0.5, 0.75]
print(indices.tolist(), times.tolist())
```

```text
[7, 5, 3] [0.0, 0.25, 0.5, 0.75]
```
