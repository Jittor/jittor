# torch.full

`torch.full(*args, **kwargs)`

<!-- implementation -->

Create a tensor of a given shape filled with one constant. Initialize class labels with integers or sample weights with floating-point values. To reuse an existing shape and dtype, see [`full_like`](torch-full-like.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Pass `size` and `fill_value` in order. Group multiple dimensions into a single argument as in `full((2, 3), 7)`. |
| `**kwargs` | Keyword arguments | None supplied | Use `full(size=(2, 3), fill_value=7)` or give just the fill value by keyword. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `size` | int or sequence of ints | Required | Nonnegative dimensions. Accepts `x.shape`. The shape `()` produces a scalar. |
| `fill_value` | Number or bool | Required | Scalar to store in every element after conversion to the result dtype. Prefer a Python scalar. |
| `dtype` | torch.dtype or None | `None` | Omit or pass `None` to infer the dtype from the fill value. An explicit dtype should be able to represent that value. |
| `device` | str, torch.device or None | `None` | Uses the current default device unless overridden. |
| `requires_grad` | bool | `False` | Set to `True` for a new gradient-tracking leaf. Use a floating-point or complex result dtype. |
| `pin_memory` | bool | `False` | Request pinned host memory for a nonempty CPU tensor. In CPU-only mode this can be a compatibility flag with no physical pinning. |

The current adapter discards `out`, `layout`, `memory_format`, and `non_blocking`. Passing `out` leaves that buffer unchanged.

## Returns and dtype inference

Returns a fresh leaf tensor of shape `size`. Native [`jittor.full`](full.en.md) names its arguments `shape` and `val` and defaults to `float32`. The compatibility layer infers the dtype from the Python fill value.

| Fill value | Default result dtype |
|---|---|
| `True` or `False` | `torch.bool` |
| Integer such as `2` | `torch.int64` |
| Float such as `2.0` | `torch.get_default_dtype()` |
| Complex number | `complex128` for a default floating dtype of `float64`, otherwise `complex64` |

## Example creating placeholder labels and initial weights

Mark unassigned labels with `-100` and set the precision of the weights explicitly. The two tensors have the same shape and different dtypes.

```python
from jittor.compat.shim import activate
activate()
import torch

labels = torch.full(size=(3,), fill_value=-100, device="cpu")
weights = torch.full(labels.shape, 0.5, dtype=torch.float32, device="cpu")
assert labels.sync().location() == weights.sync().location() == "cpu"
assert labels.dtype == torch.int64 and labels.tolist() == [-100, -100, -100]
assert weights.dtype == torch.float32 and weights.tolist() == [0.5, 0.5, 0.5]
print(labels.tolist(), weights.tolist())
```

```text
[-100, -100, -100] [0.5, 0.5, 0.5]
```
