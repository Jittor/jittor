# torch.argmax

`torch.argmax(input, dim=None, keepdim=False, keepdims=None, axis=None)`

<!-- implementation -->

Return the index of the maximum. For scores of shape `(batch, classes)`, select `dim=1` to pick the highest-scoring class for each sample.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Real-valued tensor. Each slice under comparison should have at least one element. |
| `dim` | int or None | `None` | Flatten the input by default. Select one axis to count positions within each slice. Negative axes are allowed. |
| `keepdim` | bool | `False` | Retain the reduced axis with size one. With no axis selected, retain all dimensions of a nonscalar input with size one. |
| `keepdims` | bool or None | `None` | Overrides `keepdim` when supplied with a non-`None` value. |
| `axis` | int or None | `None` | Overrides `dim` when supplied with a non-`None` value. |

## Returns and index ranges

Returns zero-based `torch.int64` indices. Native `jittor.argmax` returns `(indices, values)`. The compatibility layer extracts just the indices. For both outputs use [`torch.max(input, dim=d)`](torch-max.en.md) and unpack in the order `(values, indices)`. This function has no `out` argument.

| Input of shape `(R, C)` | Default output shape | Meaning |
|---|---|---|
| `dim=None` | `()` | Row-major flat position `i`. Use `divmod(i, C)` to recover row and column indices. |
| `dim=0` | `(C,)` | Row index of the maximum in each column. |
| `dim=-1` | `(R,)` | Column index of the maximum in each row. Use `keepdim=True` for shape `(R, 1)`. |

On CPU, tied finite extrema select the first occurrence. Out-of-range axes and zero-length reduction axes raise `IndexError`. A scalar accepts axis 0 or -1 and gives scalar index zero.

## Example comparing row labels and the global index

Classes 1 and 2 tie in the first row. The global winner is first in the second row at flat index 3.

```python
from jittor.compat.shim import activate
activate()
import torch

scores = torch.tensor([[2., 5., 5.], [7., 1., 4.]], device="cpu")
labels = torch.argmax(scores, dim=1)
flat = torch.argmax(scores, keepdim=True)
assert labels.sync().location() == "cpu" and labels.dtype == torch.int64
assert labels.tolist() == [1, 0]
assert tuple(flat.shape) == (1, 1) and flat.item() == 3
assert divmod(flat.item(), 3) == (1, 0)
print(labels.tolist(), flat.item())
```

```text
[1, 0] 3
```
