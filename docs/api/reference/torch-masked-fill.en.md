# torch.masked_fill

`torch.masked_fill(x, mask, value)`

<!-- implementation -->

Replace entries selected by a true mask with a fixed value and keep the remaining input entries. Use it to clear padding or give invalid observations a common placeholder.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | Tensor | Required | Source tensor. The top-level function uses the same argument name `x` as [`jittor.masked_fill`](masked-fill.en.md) and does not accept `input=`. |
| `mask` | Tensor | Required | Prefer a boolean tensor on the same device as `x`. A `True` entry requests replacement. The mask can broadcast to the source shape. |
| `value` | Python scalar or zero-dimensional Tensor | Required | Replacement value. Choose a value representable in the intended dtype. Keep a tensor fill value on the input device. |

## Returns and broadcasting

Returns the filled tensor and leaves the source unchanged. When the mask broadcasts to `x.shape` and the fill value is scalar, the result has the shape of `x`. This interface has no `out` or `dtype` argument. Broadcasting uses conditional selection. For a specific precision, match the dtype of `x` and the fill value in advance.

| Input shape | Mask shape | Replacement scope |
|---|---|---|
| `(N, D)` | `(N, 1)` | Entire rows |
| `(N, D)` | `(D,)` | One shared set of column flags |
| `(N, D)` | `(N, D)` | Individual elements |

For a different replacement at each position, use [`where`](torch-where.en.md) with the replacement tensor on the true branch and the original tensor on the false branch.

## Example ignoring a whole record

Broadcast a mask of shape `(3, 1)` over two columns and replace only the second row.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], device="cpu")
invalid = torch.tensor([[False], [True], [False]], device="cpu")
filled = torch.masked_fill(x, invalid, -1.)
assert filled.sync().location() == "cpu" and tuple(filled.shape) == (3, 2)
assert filled.tolist() == [[1., 2.], [-1., -1.], [5., 6.]]
assert x.tolist()[1] == [3., 4.]
print(filled.tolist())
```

```text
[[1.0, 2.0], [-1.0, -1.0], [5.0, 6.0]]
```
