# torch.Tensor.retain_grad

`torch.Tensor.retain_grad()`

<!-- implementation -->

Save the gradient of the loss with respect to an intermediate tensor in its `.grad` field during backpropagation. Use it to inspect gradients reaching a hidden layer or to check a derivative at a particular step.

## Parameters

No arguments.

## Return value and conditions

`h.retain_grad()` returns `None`. Keep a reference to `h` and call this method after producing it in the forward pass and before [backward](torch-backward.en.md). Assigning the return value back to `h` loses the tensor reference.

- `h.requires_grad` must be `True`, otherwise the method raises `RuntimeError`. Leaves requiring gradients already accumulate them, so this call has no additional effect on such leaves.
- For an intermediate connected to the loss, an ordinary backward pass populates `h.grad` with the same shape as `h`. When `backward(inputs=...)` explicitly limits the targets, the current compatibility layer accumulates gradients only for the listed targets.
- This method selects a tensor whose gradient should be stored. For another backward pass through the same graph, consider `backward(retain_graph=True)` separately. Storing intermediate gradients uses additional memory.

## Example

Let `h = 3*x` and take the sum of squares of h as the loss. Its gradient with respect to h is `2*h`. The gradient with respect to x has an additional factor of 3.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([1., -2.], device="cpu", requires_grad=True)
h = 3 * x
assert not h.is_leaf and h.requires_grad
result = h.retain_grad()
assert result is None
(h * h).sum().backward()
assert h.grad.sync().location() == x.grad.sync().location() == "cpu"
assert tuple(h.grad.shape) == tuple(h.shape) == (2,)
assert h.grad.tolist() == [6., -12.]
assert x.grad.tolist() == [18., -36.]
print(h.grad.tolist(), x.grad.tolist())
```
