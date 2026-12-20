# torch.Tensor.numpy

`torch.Tensor.numpy(*, force=False)`

<!-- implementation -->

Read a full tensor into a host NumPy array for plotting, inspecting predictions or further analysis. Jittor's current Torch compatibility layer returns an independent array. Even for CPU tensors, writing to this array leaves the tensor unchanged.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `force` | bool | `False` | Keyword-only. When true, call `detach()` before reading. The compatibility layer also permits direct reads of tensors requiring gradients by default. |

## Return value and storage

Returns a `numpy.ndarray` with the same shape as the tensor. A scalar gives a zero-dimensional array of shape `()`. Noncontiguous views are read in logical index order. The corresponding NumPy dtype is normally used, with `bfloat16` converted to `float32`.

Reading can wait for pending work and transfer data to the host. Both settings of `force` preserve the original tensor's gradient tracking. Subsequent NumPy operations stay outside the autograd graph. Use [item](torch-tensor-item.en.md) for a single value. Keep the tensor itself for further differentiable computation.

## Example

Read a tensor requiring gradients with both settings. Edit the first array and check that the tensor and the second array keep their original values.

```python
from jittor.compat.shim import activate
activate()
import torch

import numpy as np

x = torch.tensor([[1., 2.]], dtype=torch.float32, device="cpu", requires_grad=True)
a = x.numpy()
b = x.numpy(force=True)
assert x.sync().location() == "cpu" and x.requires_grad
assert a.shape == b.shape == (1, 2) and a.dtype == np.float32
np.testing.assert_array_equal(a, [[1., 2.]])
a[0, 0] = 99
np.testing.assert_array_equal(b, [[1., 2.]])
assert x.tolist() == [[1., 2.]]
print(a.tolist(), x.tolist())
```
