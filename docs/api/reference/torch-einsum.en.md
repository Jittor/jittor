# torch.einsum

`torch.einsum(*args, **kwargs)`

<!-- implementation -->

Describe how input axes align, multiply, reduce and permute with Einstein notation. This is useful for batched dot products, diagonals and multi-tensor contractions. For ordinary matrix multiplication, see [`matmul`](torch-matmul.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Supply an equation and one or more operands, or alternate tensors with subscript lists. |
| `**kwargs` | Keyword arguments | None supplied | Pass arguments positionally to the native [`jittor.einsum`](einsum.en.md) implementation. There are no `out`, `dtype` or `optimize` options here. |

## Supported forms

| Argument | Type | Usage |
|---|---|---|
| `equation` | str | Commas separate inputs. The part after `->` names the output axes in order. Use `...` for broadcastable dimensions. |
| `*operands` | Tensor | One tensor per input subscript group. With a string equation, all tensors can also be packed in a single tuple or list. Prefer matching dtypes and devices. |
| Subscript lists | list or tuple | An alternative is `einsum(x, [0, 1], w, [1, 2], [0, 2])`. Use integers in `[0, 52)` or `Ellipsis`. The last output list is optional. |

## Returns and axis rules

Returns one tensor. Matching labels across inputs must have equal sizes or a singleton size on one side. Repeating a label in one input selects a diagonal and requires equal axis lengths. Labels missing from an explicit output are summed. Without an arrow, ellipsis dimensions come first, followed by letters appearing exactly once in alphabetical order.

| Equation | Input shapes | Result |
|---|---|---|
| `ij->ji` | `(M, N)` | Transpose of shape `(N, M)` |
| `ii->i` | `(N, N)` | Diagonal of length N |
| `bij,bj->bi` | `(B, M, K)` and `(B, K)` | Matrix-vector product per batch, shape `(B, M)` |

## Example weighting features in each row

Keep the sample label `b` and sum over the feature label `f`. Both subscript forms give the same result.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 2.], [4., 3.]], device="cpu")
w = torch.tensor([2., -1.], device="cpu")
y = torch.einsum("bf,f->b", x, w)
again = torch.einsum(x, [0, 1], w, [1], [0])
assert y.sync().location() == "cpu" and tuple(y.shape) == (2,)
assert y.tolist() == again.tolist() == [0., 5.]
print(y.tolist())
```

```text
[0.0, 5.0]
```
