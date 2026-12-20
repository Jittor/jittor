# torch.bmm

`torch.bmm(*args, **kwargs)`

<!-- implementation -->

Multiply two batches of matrices in corresponding pairs. For example, stack samples and their individual projection matrices along axis zero to apply a different projection to each sample.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Pass two tensors in the order `input`, `mat2`. |
| `**kwargs` | Keyword arguments | None supplied | Use the names below for operands and output. There is no separate `dtype` or `out_dtype` option. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Left matrix batch, typically of shape `(B, M, K)`. |
| `mat2` | Tensor | Required | Right matrix batch, typically of shape `(B, K, N)`. Match the floating dtype and device of the left operand. |
| `out` | Tensor or None | `None` | Supply by keyword. The compatibility layer writes to and returns this tensor. For a shape mismatch it casts to the buffer dtype and reassigns the result. |

## Returns and shapes

For these three-dimensional inputs, returns a tensor of shape `(B, M, N)`. Entry `i` equals `torch.matmul(input[i], mat2[i])` with no summation across batches. The K dimensions must match.

Native [`jittor.bmm`](bmm.en.md) checks that both ranks exceed two and delegates to native matrix multiplication. It can therefore accept extra batch axes or broadcastable batch sizes. For intentional batch broadcasting or a two-dimensional operand, prefer [`matmul`](torch-matmul.en.md).

## Example using separate coefficients for each sample

The first pair computes a sum and the second computes a difference. Write the result into a preallocated tensor.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[[3., 1.]], [[3., 1.]]], device="cpu")
w = torch.tensor([[[1.], [1.]], [[1.], [-1.]]], device="cpu")
out = torch.zeros((2, 1, 1), device="cpu")
y = torch.bmm(input=x, mat2=w, out=out)
assert y is out and y.sync().location() == "cpu"
assert tuple(y.shape) == (2, 1, 1) and y.tolist() == [[[4.]], [[2.]]]
print(y.tolist())
```

```text
[[[4.0]], [[2.0]]]
```
