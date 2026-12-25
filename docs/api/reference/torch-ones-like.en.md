# torch.ones_like

`torch.ones_like(*args, **kwargs)`

<!-- implementation -->

Create ones with the same shape as a reference tensor. Use them to mark every position in a variable-length sequence as valid or to give each loss term equal initial weight.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Pass the reference first, as in `ones_like(x)`. |
| `**kwargs` | Keyword arguments | None supplied | Pass construction options by name. The native reference parameter is `x`. Using `input=` raises `TypeError` here. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | Tensor | Required | Supplies shape and default dtype. The values of its elements do not affect the result. |
| `dtype` | torch.dtype or None | `None` | Omit or pass `None` to use `x.dtype`. Request `torch.bool` for a tensor of `True` values. |
| `device` | str, torch.device or None | `None` | Follows the positional reference tensor unless overridden. |
| `requires_grad` | bool | `False` | Set to `True` for a new gradient-tracking leaf. Use a floating-point or complex result dtype. |
| `pin_memory` | bool | `False` | Request pinned host memory for a nonempty CPU tensor. In CPU-only mode this can be a compatibility flag with no physical pinning. |

The current adapter discards `out`, `layout`, `memory_format`, and `non_blocking`. Passing `out` leaves that buffer unchanged.

## Returns and dtype conversion

Returns an independent leaf tensor of shape `x.shape`. It defaults to gradients disabled and inherits no gradient history from the reference. Changing the result leaves the reference unchanged.

Native [`jittor.ones_like`](ones-like.en.md) accepts only a tensor. The compatibility layer also accepts `dtype` and casts after construction when needed. To specify dimensions directly, see [`ones`](torch-ones.en.md). For other constants use [`full_like`](torch-full-like.en.md).

## Example creating weights and a mask from class IDs

Integer class IDs supply the batch shape. The weights use floating-point values and the mask uses booleans.

```python
from jittor.compat.shim import activate
activate()
import torch

ids = torch.tensor([[4, 1], [2, 0]], dtype=torch.int64, device="cpu")
weights = torch.ones_like(ids, dtype=torch.float32)
mask = torch.ones_like(ids, dtype=torch.bool)
assert weights.sync().location() == mask.sync().location() == "cpu"
assert tuple(weights.shape) == (2, 2) and weights.dtype == torch.float32
assert weights.tolist() == [[1., 1.], [1., 1.]]
assert mask.dtype == torch.bool and mask.tolist() == [[True, True], [True, True]]
print(mask.tolist())
```

```text
[[True, True], [True, True]]
```
