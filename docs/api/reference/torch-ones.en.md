# torch.ones

`torch.ones(*args, **kwargs)`

<!-- implementation -->

Create a tensor of ones with a specified shape. Use it for multiplicative coefficients or select `torch.bool` to mark every position as valid. With an existing reference tensor, see [`ones_like`](torch-ones-like.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Pass individual dimensions as in `ones(2, 3)` or a single shape as in `ones((2, 3))`. |
| `**kwargs` | Keyword arguments | None supplied | With no positional arguments, supply the shape through `size=`. Prefer keyword arguments for dtype, device and gradient options. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `size` | int or sequence of ints | Empty tuple | Nonnegative sizes. A single integer gives a vector length. An empty tuple `()` gives a scalar. |
| `dtype` | torch.dtype or None | `None` | Omitting the dtype or passing `None` selects `torch.get_default_dtype()`. Integer outputs contain 1 and boolean outputs contain `True`. |
| `device` | str, torch.device or None | `None` | Uses the current default device unless overridden. |
| `requires_grad` | bool | `False` | Set to `True` for a new gradient-tracking leaf. Use a floating-point or complex result dtype. |
| `pin_memory` | bool | `False` | Request pinned host memory for a nonempty CPU tensor. In CPU-only mode this can be a compatibility flag with no physical pinning. |

The current adapter discards `out`, `layout`, `memory_format`, and `non_blocking`. Passing `out` leaves that buffer unchanged.

## Returns and shapes

Returns a new independent tensor. `torch.ones(1)` is a length-one vector and `torch.ones(())` is a scalar. Any zero dimension gives zero elements. A negative dimension raises `RuntimeError`.

Native [`jittor.ones`](ones.en.md) defaults to `float32`. The compatibility layer reads the Torch default floating dtype. For another constant, use [`full`](torch-full.en.md).

## Example initializing feature scales

Give each feature one coefficient. Shape `(1, 3)` broadcasts over both input rows. Initial values of one preserve all features.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[2., 3., 4.], [5., 6., 7.]], device="cpu")
scale = torch.ones(size=(1, 3), dtype=x.dtype, device="cpu")
assert scale.sync().location() == "cpu" and tuple(scale.shape) == (1, 3)
assert scale.tolist() == [[1., 1., 1.]]
assert (x * scale).tolist() == x.tolist()
print(scale.tolist())
```

```text
[[1.0, 1.0, 1.0]]
```
