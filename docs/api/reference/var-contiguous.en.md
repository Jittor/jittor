# jittor.Var.contiguous

`jittor.Var.contiguous(x)`

<!-- implementation -->

Obtain a contiguous layout in the tensor's current logical order. After a transpose or slice, logically adjacent elements may be separated in storage. Use `x.contiguous()` before merging such axes or calling an operation that requires contiguous storage.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Input tensor. The receiver is supplied automatically by `x.contiguous()`, so no additional argument is needed. |

## Return value and storage

Returns a contiguous `jt.Var` preserving shape, dtype, axis order and the value at every position. Contiguity describes how elements are arranged in storage. `x.transpose(0, 1).contiguous()` keeps the transposed shape and values.

- For an already contiguous input, the current implementation forwards the input directly. The result may share storage with the original. Use `x.clone()` for an independently editable copy.
- For a noncontiguous input, the operation reads elements according to the original strides and writes them in contiguous order. This can require extra memory. For shape changes alone, [reshape](var-reshape.en.md) already handles contiguity when needed.
- `contiguous()` preserves the gradient path and passes gradients back at corresponding positions. It does not read values into Python. To inspect values, use `.tolist()` or [numpy](var-numpy.en.md).

## Example

Transpose a matrix, obtain a contiguous layout and use [view](var-view.en.md) to flatten it. The result lists the original columns in turn. Finally check the gradient of the sum of squares with respect to the original input.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1., 2., 3.], [4., 5., 6.]])
packed = x.transpose(0, 1).contiguous()
flat = packed.view(-1)
dx = jt.grad((flat * flat).sum(), x)
assert packed.sync().location() == "cpu"
assert list(packed.shape) == [3, 2]
assert flat.tolist() == [1., 4., 2., 5., 3., 6.]
assert dx.tolist() == [[2., 4., 6.], [8., 10., 12.]]
```
