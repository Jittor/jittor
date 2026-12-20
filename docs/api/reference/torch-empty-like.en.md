# torch.empty_like

`torch.empty_like(*args, **kwargs)`

<!-- implementation -->

Allocate storage with the shape of an existing tensor. Ordinary output has undefined initial values. Write every element before reading, printing or computing with it. For known initial values, use [`zeros_like`](torch-zeros-like.en.md) or [`full_like`](torch-full-like.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Pass the reference first and specify other options by keyword. |
| `**kwargs` | Keyword arguments | None supplied | Use the names below. Pass the reference positionally for automatic device selection from the input. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Supplies shape, default dtype and storage order where supported. |
| `dtype` | torch.dtype or None | `None` | Omit or pass `None` to use `input.dtype`. An explicit dtype allocates storage for that type. |
| `device` | str, torch.device or None | `None` | Follows the positional reference tensor unless overridden. |
| `requires_grad` | bool | `False` | Set to `True` for a new gradient-tracking leaf. Use a floating-point or complex result dtype. |
| `pin_memory` | bool | `False` | Request pinned host memory for a nonempty CPU tensor. In CPU-only mode this can be a compatibility flag with no physical pinning. |
| `memory_format` | Memory format | `torch.preserve_format` | Preserve dense axis order where possible. Use `torch.contiguous_format` for standard contiguous storage or `torch.channels_last_3d` for five-dimensional data. |

The current adapter discards `out`, `layout`, and `non_blocking`. Passing `out` leaves that buffer unchanged.

## Returns and storage order

Returns an independent leaf tensor with the shape of the reference. Gradient tracking is disabled by default. If you specify `requires_grad=True`, initialize with `fill_` or `copy_` inside `torch.no_grad()`.

- The default preserves dense axis order where possible, including for transposed views with positive strides. Gaps in sliced storage may be compacted, so individual strides can change.
- `torch.channels_last_3d` requires five dimensions. The logical shape remains `(N, C, D, H, W)` with physical order `(N, D, H, W, C)`. Other formats may have no specialized implementation.
- Materializing an emulated `meta` buffer with retained data can copy its existing contents. For ordinary use, always treat the result as uninitialized.

## Example filling a buffer before inspecting its contents

The reference is a transposed view. Request contiguous storage for the new buffer with the same logical shape.

```python
from jittor.compat.shim import activate
activate()
import torch

source = torch.tensor([[1., 2., 3.], [4., 5., 6.]], device="cpu").T
buffer = torch.empty_like(source, memory_format=torch.contiguous_format)
buffer.fill_(-2.)
assert buffer.sync().location() == "cpu" and tuple(buffer.shape) == (3, 2)
assert buffer.is_contiguous() and buffer.dtype == source.dtype
assert buffer.tolist() == [[-2., -2.], [-2., -2.], [-2., -2.]]
assert source.tolist() == [[1., 4.], [2., 5.], [3., 6.]]
print(buffer.tolist())
```

```text
[[-2.0, -2.0], [-2.0, -2.0], [-2.0, -2.0]]
```
