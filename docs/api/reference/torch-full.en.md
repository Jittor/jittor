# torch.full

`torch.full(size, fill_value, *, out=None, dtype=None, layout=None, device=None, requires_grad=False, pin_memory=False)`

<!-- implementation -->

Create a tensor of a given shape filled with one constant. Initialize class labels with integers or sample weights with floating-point values. To reuse an existing shape and dtype, see [`full_like`](torch-full-like.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `size` | int or sequence of ints | Required | Nonnegative dimensions. Accepts `x.shape`. The shape `()` produces a scalar. |
| `fill_value` | Number or bool | Required | Constant to store in each element. A zero-dimensional tensor with data and no gradient requirement is also accepted. |
| `out` | Tensor or None | `None` | Fill and return this buffer. Its shape must match `size`. With gradient tracking enabled, the buffer must have `requires_grad=False`. |
| `dtype` | torch.dtype or None | `None` | Inferred from the fill value unless `out` supplies the dtype. An explicit dtype must match `out`. |
| `layout` | torch.layout or None | `None` | Accepts `None` or `torch.strided`. |
| `device` | str, torch.device or None | `None` | Uses the default device unless `out` supplies the device. An explicit device must match `out`. |
| `requires_grad` | bool | `False` | A value of `True` requires a floating-point or complex result. |
| `pin_memory` | bool | `False` | Request pinned host memory for a nonempty CPU tensor. In CPU-only mode this can be a compatibility flag with no physical pinning. |

## Returns and dtype inference

Create a leaf tensor of shape `size` or return the supplied `out` after filling it. A shape mismatch with `out` raises `NotImplementedError`. Native [`jittor.full`](full.en.md) names its arguments `shape` and `val` and defaults to `float32`. The compatibility layer infers the dtype from the Python fill value.

| Fill value | Default result dtype |
|---|---|
| `True` or `False` | `torch.bool` |
| Integer such as `2` | `torch.int64` |
| Float such as `2.0` | `torch.get_default_dtype()` |
| Complex number | A default dtype of `float32` gives `complex64` and `float64` gives `complex128`. For any other default dtype, specify a complex dtype explicitly. |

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
buffer = torch.empty_like(weights)
assert torch.full((3,), 0.5, out=buffer) is buffer
assert buffer.tolist() == weights.tolist()
print(labels.tolist(), weights.tolist())
```

```text
[-100, -100, -100] [0.5, 0.5, 0.5]
```
