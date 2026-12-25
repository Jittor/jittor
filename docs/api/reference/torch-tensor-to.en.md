# torch.Tensor.to

`torch.Tensor.to(*args, **kwargs)`

<!-- implementation -->

Convert a tensor to a target device or dtype. Common forms include `x.to(torch.float32)`, `x.to(device="cpu", dtype=torch.float64)` and `x.to(other)`. The last form takes the device and dtype from another tensor while keeping the values and shape of x.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `*args` | dtype, device or reference tensor | none | Accepts a `torch.dtype`, device string, `torch.device`, device index or reference tensor. An integer value denotes an accelerator index. Specify integer types with dtype objects such as `torch.int64`. |
| `**kwargs` | keyword arguments | none | Accepts `device`, `dtype`, `copy`, `memory_format` and `non_blocking`. Unknown keywords raise `TypeError`. |

## Return value and conversion options

Returns a `torch.Tensor` of the same shape. An unspecified device or dtype normally stays unchanged. Casting can change precision. Converting floating-point values to integers drops the fractional part.

- `copy` defaults to `False`. If the device, dtype and layout match, the original object can be returned. Pass `copy=True` for independent storage even when the target matches the input.
- `memory_format` accepts `torch.preserve_format`, `torch.contiguous_format` and, for five-dimensional inputs, `torch.channels_last_3d`.
- The current compatibility layer accepts `non_blocking` but does not use it to select a transfer mode. This flag alone provides no guarantee of overlap with computation.

## Example

Use a scalar as a dtype and device reference to convert an integer matrix to FP32. Then request a same-type copy and check the values and storage addresses.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64, device="cpu")
reference = torch.tensor(0., dtype=torch.float32, device="cpu")
y = x.to(reference)
z = y.to(device="cpu", dtype=torch.float32, copy=True)
assert y.sync().location() == z.sync().location() == "cpu"
assert tuple(y.shape) == (2, 2) and y.dtype == z.dtype == torch.float32
assert y.tolist() == z.tolist() == [[1., 2.], [3., 4.]]
assert x.dtype == torch.int64 and z.data_ptr() != y.data_ptr()
print(y.tolist())
```
