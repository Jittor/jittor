# torch.min

`torch.min(input, *args, **kwargs)`

<!-- implementation -->

Find the minimum in a set of values. Specify an axis to get the position of each minimum as well. Comparing with a second tensor elementwise can cap values.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Real-valued tensor to compare. The selected reduction axis must be nonempty. |
| `*args` | Positional arguments | None supplied | Supply a dimension and optional `keepdim`, or a second tensor for elementwise comparison. |
| `**kwargs` | Keyword arguments | None supplied | Use `dim`, `keepdim` or `other`. Keep the two forms separate. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `dim` | int or None | `None` | A single reduction axis. Negative indices are allowed. The alias `axis` applies when `dim` is absent. |
| `keepdim` | bool | `False` | Retain the chosen axis with size one for both values and indices. Has no effect on a global reduction. |
| `other` | Tensor or None | `None` | Second tensor. Select the smaller element at each broadcast position. A positional integer is interpreted as an axis number. |

## Returns and shapes

| Call | Result |
|---|---|
| `torch.min(x)` | Scalar tensor holding the global minimum. |
| `torch.min(x, dim=d)` | Named tuple `(values, indices)`. The `values` field gives each group's minimum. The `indices` field contains zero-based `torch.int64` positions along `d`. Both tensors have the same shape, dropping that axis by default. |
| `torch.min(x, other)` | One tensor with the broadcast shape of both inputs. |

The compatibility layer retains native Jittor's `keepdims` spelling. Passing this keyword with the final `s` selects the native reduction and returns values alone. For indices use `keepdim` or [`argmin`](torch-argmin.en.md). For values alone across multiple dimensions, use `torch.amin`. The three standard forms leave `out` unchanged, so use the returned result.

## Example comparing travel times across time slots

Each row represents a route and each column a time slot. Reducing axis zero gives the faster route in each slot.

```python
from jittor.compat.shim import activate
activate()
import torch

times = torch.tensor([[8., 6., 9.], [7., 8., 5.]], device="cpu")
values, routes = torch.min(times, dim=0)
assert values.sync().location() == "cpu" and tuple(values.shape) == (3,)
assert values.tolist() == [7., 6., 5.]
assert routes.dtype == torch.int64 and routes.tolist() == [1, 0, 1]
assert torch.min(times).item() == 5.
limit = torch.tensor([7., 7., 7.], device="cpu")
assert torch.min(times, other=limit).tolist() == [[7., 6., 7.], [7., 7., 5.]]
print(values.tolist(), routes.tolist())
```

```text
[7.0, 6.0, 5.0] [1, 0, 1]
```
