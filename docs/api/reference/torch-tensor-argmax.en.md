# torch.Tensor.argmax

`torch.Tensor.argmax(input, dim=None, keepdim=False, keepdims=None, axis=None)`

<!-- implementation -->

Return the position of the highest score, for example the predicted class index for each sample. The method `x.argmax(dim=d)` shares its implementation with [`torch.argmax(x, dim=d)`](torch-argmax.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Supplied automatically by the calling tensor `x`. Pass it explicitly when calling `torch.Tensor.argmax(x)`. |
| `dim` | int or None | `None` | Flatten all entries by default. A single axis gives local positions along that axis. Negative indices count from the end. |
| `keepdim` | bool | `False` | Retain the reduced axis with size one. If `dim` is omitted, keep every dimension of a nonscalar input with size one. |
| `keepdims` | bool or None | `None` | Overrides `keepdim` when non-`None`. |
| `axis` | int or None | `None` | Overrides `dim` when non-`None`. |

## Returns and shapes

Returns zero-based `torch.int64` indices. Native [`jittor.argmax`](argmax.en.md) returns `(indices, values)`. This method gives only indices. For the maximum values as well, call [`x.max(dim=d)`](torch-tensor-max.en.md) and unpack `(values, indices)` in that order. There is no `out` option here.

For shape `(R, C)`, `dim=0` returns a row index per column with shape `(C,)`. Using `dim=1` returns a column index per row with shape `(R,)`. A global reduction gives a flat index i. Use `divmod(i, C)` to recover the row and column. A scalar input with axis 0 or -1 gives scalar index zero.

On CPU, tied finite maximum values select the first occurrence. Invalid axes and empty reduction axes raise `IndexError`.

## Example retaining an axis to retrieve scores

Each row represents one sample. Keep class indices as a single column and pass them to [`gather`](torch-gather.en.md) to recover the selected scores.

```python
from jittor.compat.shim import activate
activate()
import torch

scores = torch.tensor([[1., 2., 7.], [5., 3., 4.]], device="cpu")
labels = scores.argmax(dim=-1, keepdim=True)
assert labels.sync().location() == "cpu" and labels.dtype == torch.int64
assert tuple(labels.shape) == (2, 1) and labels.tolist() == [[2], [0]]
selected = torch.gather(scores, 1, labels)
assert selected.tolist() == [[7.], [5.]]
print(labels.tolist(), selected.tolist())
```

```text
[[2], [0]] [[7.0], [5.0]]
```
