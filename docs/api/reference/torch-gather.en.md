# torch.gather

`torch.gather(*args, **kwargs)`

<!-- implementation -->

Select one input element per output position. The index tensor supplies the coordinate on the chosen axis. All other coordinates come from the output position itself. For example, retrieve scores using different class indices for each sample.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Pass `input`, `dim` and `index` in order. |
| `**kwargs` | Keyword arguments | None supplied | Use the names below. Pass `sparse_grad` and `out` by keyword. There is no `axis` or `dtype` option. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Source of rank at least one. In native [`jittor.gather`](gather.en.md) this argument is named `x`. |
| `dim` | int | Required | Axis whose coordinates come from the index tensor. Negative axes are supported. |
| `index` | Integer Tensor | Required | Entries should lie in `[0, input.shape[dim])`. Prefer `torch.int64` on the input device. Repeated positions are allowed. |
| `sparse_grad` | bool | `False` | The compatibility layer accepts and ignores this keyword. Setting it to `True` does not enable sparse gradients. |
| `out` | Tensor or None | `None` | Write to and return this tensor. For a shape mismatch the result is cast to the buffer dtype before reassignment. Match the input device and dtype. |

## Returns and index shapes

The default result has the shape of `index` and dtype of `input`. A nonempty index must have the input rank. Each axis except `dim` must be no larger than its counterpart in the input. There is no automatic broadcasting. Empty indices give empty results of the corresponding shape.

For two dimensions and axis 1, `result[i, j] = input[i, index[i, j]]`. When every row needs the same list of columns, use [`index_select`](torch-index-select.en.md).

## Example selecting different columns per row

Use columns 2 and 0 for the first row. Select column 1 twice for the second row. Column indices start at zero.

```python
from jittor.compat.shim import activate
activate()
import torch

scores = torch.tensor([[4., 7., 2.], [8., 5., 6.]], device="cpu")
idx = torch.tensor([[2, 0], [1, 1]], dtype=torch.int64, device="cpu")
picked = torch.gather(scores, dim=1, index=idx)
assert picked.sync().location() == "cpu" and tuple(picked.shape) == (2, 2)
assert picked.dtype == scores.dtype and picked.tolist() == [[2., 4.], [5., 5.]]
print(picked.tolist())
```

```text
[[2.0, 4.0], [5.0, 5.0]]
```
