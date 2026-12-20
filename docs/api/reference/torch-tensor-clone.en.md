# torch.Tensor.clone

`torch.Tensor.clone(input, *, memory_format=None)`

<!-- implementation -->

Copy tensor values into independent storage while keeping the autograd path. Use this when a branch needs a separate copy of an intermediate value and its loss should still differentiate through the input.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `input` | torch.Tensor | supplied by instance | In `x.clone()`, the tensor `x` supplies this argument. |
| `memory_format` | memory format or None | `None` | Keyword-only. Preserves the layout when possible. Accepts `torch.preserve_format`, `torch.contiguous_format` and, for five dimensions, `torch.channels_last_3d`. |

## Return value and storage

Returns a new `torch.Tensor` with the same shape, dtype, device and value at each index. By default, dense inputs without overlap can keep their strides, including ordinary matrix transposes. For slices with gaps or expanded views with overlapping elements, the compatibility layer copies logical elements into contiguous storage.

If only contiguity matters, [contiguous](torch-tensor-contiguous.en.md) can reuse an object whose layout already matches. To save an independent parameter snapshot without a gradient path, use `x.detach().clone()`. Calling [detach](torch-tensor-detach.en.md) alone still shares storage.

If you will immediately overwrite the original through another detached view, first finish the snapshot with `x.detach().clone().sync()`. A pending copy can otherwise observe the new values in the current compatibility layer. See [the snapshot example](../../tutorials/gradient_branches.en.md).

## Example

Check that the copy occupies a different address, then differentiate the sum of its squared values. The original leaf receives the gradient `2*x`.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([1., -3.], device="cpu", requires_grad=True)
y = x.clone()
assert y.sync().location() == "cpu" and y.requires_grad
assert y.data_ptr() != x.data_ptr()
assert y.tolist() == [1., -3.]
(y * y).sum().backward()
assert x.grad.tolist() == [2., -6.]
print(y.tolist(), x.grad.tolist())
```
