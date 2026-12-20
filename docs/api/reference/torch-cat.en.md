# torch.cat

`torch.cat(tensors, dim=0, out=None, axis=None)`

<!-- implementation -->

Join tensors end to end along an existing axis, for example to combine two sets of features for the same samples. To identify inputs along a new axis, see [`stack`](torch-stack.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `tensors` | List or tuple of tensors | Required | Nonempty sequence. Ordinary dense inputs should have the same device, rank and sizes outside the joining axis. |
| `dim` | int | `0` | Axis to join. Defaults to the first axis. Use `-1` for the last. |
| `out` | Tensor or None | `None` | For dense tensors, copies the result into this tensor with `copy_` and returns it. Match the output shape and dtype in advance. |
| `axis` | int or None | `None` | Alias for `dim`. Takes precedence when provided with a non-`None` value. |

## Returns and shapes

Returns a tensor of unchanged rank. The joined axis has the sum of the input lengths along that axis. For example, `(N, 2)` and `(N, 3)` joined along axis 1 give `(N, 5)`. Other axes do not broadcast. Use [`split`](torch-split.en.md) with the original widths to separate the fields again.

The ordinary dense path chooses a common dtype for mixed inputs using `torch.result_type` before calling native [`jittor.concat`](concat.en.md). There is no separate `dtype` option. Empty tensors may accompany nonempty tensors. When only one input is nonempty, the result can reuse that tensor. Call `clone()` before making independent changes.

## Example appending a column to each record

Place the single column of the second tensor after both original columns.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 2.], [3., 4.]], device="cpu")
extra = torch.tensor([[8.], [9.]], device="cpu")
out = torch.zeros((2, 3), device="cpu")
y = torch.cat([x, extra], axis=-1, out=out)
assert y is out and y.sync().location() == "cpu"
assert tuple(y.shape) == (2, 3)
assert y.tolist() == [[1., 2., 8.], [3., 4., 9.]]
print(y.tolist())
```

```text
[[1.0, 2.0, 8.0], [3.0, 4.0, 9.0]]
```
