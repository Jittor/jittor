# torch.repeat_interleave

`torch.repeat_interleave(x, repeats=None, dim=None, output_size=None)`

<!-- implementation -->

Repeat each element or slice consecutively. Counts `[2, 0, 1]` keep two copies of the first item, skip the second and keep one copy of the third. Passing only counts generates the corresponding source indices.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | Tensor | Required | Data to repeat. When `repeats` is omitted, supply a one-dimensional `int32` or `int64` count tensor here. The argument is named `x` and does not accept `input=`. |
| `repeats` | int, integer Tensor, integer sequence or None | `None` | Use one nonnegative integer for all positions or one count per position on the selected axis. A single count also expands along the axis. |
| `dim` | int or None | `None` | Flatten before repeating by default. Negative axes are supported. Must be `None` in the counts-only form. |
| `output_size` | int or None | `None` | Expected length of the repeated axis. Must match the sum of all counts. This option performs no padding or truncation. |

## Returns and limits

When `repeats` is supplied, the result retains the input dtype. For `x` of shape `(N, D)`, `dim=0` repeats whole rows to give `(sum(repeats), D)`, or `(N*r, D)` for a uniform count r. Omitting the axis gives a vector.

The counts-only form returns a one-dimensional index tensor with the count dtype. Combine it with [`index_select`](torch-index-select.en.md) to reuse one repetition order for several inputs.

Negative counts and inconsistent `output_size` values raise `RuntimeError`. The compatibility layer follows the signature of native [`jittor.repeat_interleave`](repeat-interleave.en.md) and has no `axis`, `dtype` or `out` options. The general per-position implementation can read the counts on the host.

## Example copying whole rows by count

Check both the source indices from counts alone and the repeated rows from the data form.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], device="cpu")
counts = torch.tensor([2, 0, 1], dtype=torch.int64, device="cpu")
ids = torch.repeat_interleave(counts)
y = torch.repeat_interleave(x, counts, dim=0, output_size=3)
assert ids.tolist() == [0, 0, 2]
assert y.sync().location() == "cpu" and tuple(y.shape) == (3, 2)
assert y.tolist() == [[1., 2.], [1., 2.], [5., 6.]]
print(ids.tolist(), y.tolist())
```

```text
[0, 0, 2] [[1.0, 2.0], [1.0, 2.0], [5.0, 6.0]]
```
