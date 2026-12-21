# torch.argmin

`torch.argmin(input, dim=None, keepdim=False, keepdims=None, axis=None)`

<!-- implementation -->

Return the index of the minimum. For distances of shape `(queries, candidates)`, select `dim=1` to find the nearest candidate for each query.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Real-valued tensor. Each slice under comparison should have at least one element. |
| `dim` | int or None | `None` | Flatten the input by default. Select one axis to count positions within each slice. Negative axes are allowed. |
| `keepdim` | bool | `False` | Retain the reduced axis with size one. With no axis selected, retain all dimensions of a nonscalar input with size one. |
| `keepdims` | bool or None | `None` | Overrides `keepdim` when supplied with a non-`None` value. |
| `axis` | int or None | `None` | Overrides `dim` when supplied with a non-`None` value. |

## Returns and index ranges

Returns zero-based `torch.int64` indices. Native `jittor.argmin` returns `(indices, values)`. The compatibility layer extracts just the indices. For both outputs use [`torch.min(input, dim=d)`](torch-min.en.md) and unpack in the order `(values, indices)`. This function has no `out` argument.

| Input of shape `(R, C)` | Default output shape | Meaning |
|---|---|---|
| `dim=None` | `()` | Row-major flat position `i`. Use `divmod(i, C)` to recover row and column indices. |
| `dim=0` | `(C,)` | Row index of the minimum in each column. |
| `dim=-1` | `(R,)` | Column index of the minimum in each row. Use `keepdim=True` for shape `(R, 1)`. |

On CPU, tied finite extrema select the first occurrence. Out-of-range axes and zero-length reduction axes raise `IndexError`. A scalar accepts axis 0 or -1 and gives scalar index zero.

## Example selecting the nearest candidate per query

Each row gives distances for one query. Keeping the candidate axis lets `gather` retrieve the selected distance in each row.

```python
from jittor.compat.shim import activate
activate()
import torch

distances = torch.tensor([[4., 2., 5.], [6., 3., 1.]], device="cpu")
nearest = torch.argmin(distances, dim=-1, keepdim=True)
assert nearest.sync().location() == "cpu" and nearest.dtype == torch.int64
assert tuple(nearest.shape) == (2, 1) and nearest.tolist() == [[1], [2]]
values = torch.gather(distances, 1, nearest)
assert values.tolist() == [[2.], [1.]]
assert torch.argmin(distances).item() == 5
print(nearest.tolist(), values.tolist())
```

```text
[[1], [2]] [[2.0], [1.0]]
```
