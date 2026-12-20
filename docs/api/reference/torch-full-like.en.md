# torch.full_like

`torch.full_like(*args, **kwargs)`

<!-- implementation -->

Fill a fresh tensor with a constant using a reference for shape and default dtype. Create weights, thresholds or missing-value markers for changing batch sizes.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Pass the reference first and the fill value second, as in `full_like(x, -1)`. |
| `**kwargs` | Keyword arguments | None supplied | You can also write `full_like(x, fill_value=-1)`. Pass the reference positionally because `input=` is unsupported here. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | Tensor | Required | Supplies the result shape and default dtype. |
| `fill_value` | Number or bool | Required | Scalar converted to the result dtype and stored in every position. |
| `dtype` | torch.dtype or None | `None` | Omit or pass `None` to inherit `x.dtype`. The fill value itself does not change the default result dtype. |
| `device` | str, torch.device or None | `None` | Follows the positional reference tensor unless overridden. |
| `requires_grad` | bool | `False` | Set to `True` for a new gradient-tracking leaf. Use a floating-point or complex result dtype. |
| `pin_memory` | bool | `False` | Request pinned host memory for a nonempty CPU tensor. In CPU-only mode this can be a compatibility flag with no physical pinning. |

The current adapter discards `out`, `layout`, `memory_format`, and `non_blocking`. Passing `out` leaves that buffer unchanged.

## Returns and dtype selection

Returns a new leaf tensor of shape `x.shape` with storage independent of the reference and gradients disabled by default. The compatibility layer maps `fill_value` to the `val` argument of native [`jittor.full_like`](full-like.en.md).

When `x` contains integers and the fill value is `0.5`, request a floating `dtype` to retain the fractional part. To infer the dtype from the fill value, use [`torch.full(x.shape, 0.5, device=x.device)`](torch-full.en.md).

## Example assigning equal weights to records

Integer IDs and weights share the same shape. Four weights of one quarter sum to one.

```python
from jittor.compat.shim import activate
activate()
import torch

ids = torch.tensor([6, 2, 1, 7], dtype=torch.int64, device="cpu")
weights = torch.full_like(ids, fill_value=0.25, dtype=torch.float32)
assert weights.sync().location() == "cpu" and tuple(weights.shape) == (4,)
assert weights.dtype == torch.float32 and weights.sum().item() == 1.
assert weights.tolist() == [0.25, 0.25, 0.25, 0.25]
assert ids.tolist() == [6, 2, 1, 7]
print(weights.tolist())
```

```text
[0.25, 0.25, 0.25, 0.25]
```
