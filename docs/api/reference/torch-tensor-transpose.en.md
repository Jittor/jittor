# torch.Tensor.transpose

`torch.Tensor.transpose(dim0, dim1)`

<!-- implementation -->

Swap two axes and leave the others in place. For a batch of matrices of shape `(B, M, N)`, `x.transpose(-2, -1)` transposes each sample independently and gives `(B, N, M)`.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `dim0` | int | required | First axis to swap, indexed in the original tensor. |
| `dim1` | int | required | Second axis to swap, also indexed in the original tensor. Both indices may be negative. |

## Return value and storage

Returns a `torch.Tensor` view that shares storage and swaps the sizes and strides of the two axes. Dtype and device are preserved. Autograd restrictions on in-place edits still apply. Complex elements keep their values. Call `conj()` as well for a conjugate transpose.

For a nonscalar tensor of rank R, valid axis indices range from `-R` to `R-1`. Swapping an axis with itself preserves the index mapping. The compatibility layer also accepts a full permutation as an extension. Use [permute](torch-tensor-permute.en.md) to specify all axes in portable code.

## Example

Swap the last two axes of a batch of matrices. The first column of the first matrix becomes its first row, and the second matrix stays at the same batch index.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[[1, 2, 3], [4, 5, 6]],
                  [[7, 8, 9], [10, 11, 12]]], device="cpu")
y = x.transpose(-2, -1)
assert tuple(y.shape) == (2, 3, 2)
assert y.tolist() == [[[1, 4], [2, 5], [3, 6]],
                      [[7, 10], [8, 11], [9, 12]]]
assert y.data_ptr() == x.data_ptr()
print(tuple(y.shape))
```
