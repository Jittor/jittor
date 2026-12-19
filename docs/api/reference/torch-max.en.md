# torch.max

`torch.max(input, *args, **kwargs)`

<!-- implementation -->

Find the highest score and its position or compare two sets of scores. One tensor alone gives the global maximum. Specify the class axis to get the winning class per record.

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
| `other` | Tensor or None | `None` | Second tensor. Select the larger element at each broadcast position. A positional integer is interpreted as an axis number. |

## Returns and shapes

| Call | Result |
|---|---|
| `torch.max(x)` | Scalar tensor holding the global maximum. |
| `torch.max(x, dim=d)` | Named tuple `(values, indices)`. The `values` field gives each group's maximum. The `indices` field contains zero-based `torch.int64` positions along `d`. Both tensors have the same shape, dropping that axis by default. |
| `torch.max(x, other)` | One tensor with the broadcast shape of both inputs. |

The compatibility layer retains native Jittor's `keepdims` spelling. Passing this keyword with the final `s` selects the native reduction and returns values alone. For indices use `keepdim` or [`argmax`](torch-argmax.en.md). For values alone across multiple dimensions, use `torch.amax`. The three standard forms leave `out` unchanged, so use the returned result.

## Example selecting the best score per sample

Find the winning score and class index in each row, then compare all entries with class-specific reference scores.

```python
from jittor.compat.shim import activate
activate()
import torch

scores = torch.tensor([[2., 7., 1.], [9., 4., 6.]], device="cpu")
best = torch.max(scores, dim=-1, keepdim=True)
assert best.values.sync().location() == "cpu" and tuple(best.values.shape) == (2, 1)
assert best.values.tolist() == [[7.], [9.]]
assert best.indices.dtype == torch.int64 and best.indices.tolist() == [[1], [0]]
assert torch.max(scores).item() == 9.
reference = torch.tensor([3., 5., 2.], device="cpu")
assert torch.max(scores, reference).tolist() == [[3., 7., 2.], [9., 5., 6.]]
print(best.values.tolist(), best.indices.tolist())
```

```text
[[7.0], [9.0]] [[1], [0]]
```
