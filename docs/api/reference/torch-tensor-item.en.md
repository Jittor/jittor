# torch.Tensor.item

`torch.Tensor.item()`

<!-- implementation -->

Read a tensor containing exactly one element as a Python scalar. Typical uses include logging a loss, displaying a count and evaluating a Python condition.

## Parameters

No arguments.

## Return value and readback

The tensor must contain one element. Valid shapes include `()`, `(1,)` and `(1, 1)`. Empty tensors and tensors with multiple elements raise an error. For a batch average, call `scores.mean().item()`. Use [numpy](torch-tensor-numpy.en.md) to read every element.

| Tensor element type | Python return type |
|---|---|
| Boolean | `bool` |
| Integer | `int` |
| Floating point | `float` |
| Complex | `complex` |

Reading a value can wait for pending computation. The compatibility layer can read the scalar while keeping the tensor and its aliases on their original device. Keep the loss tensor for `backward()` during training. The Python value returned by `item()` has no gradient path.

## Example

Compute a loss from a one-element tensor and read the value for logging. Backpropagation still starts from the original loss tensor.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[3.]], device="cpu", requires_grad=True)
loss = (x * x).sum()
logged = loss.item()
assert loss.sync().location() == "cpu"
assert isinstance(logged, float) and logged == 9.0
assert x.item() == 3.0
loss.backward()
assert x.grad.tolist() == [[6.]]
print(logged, x.grad.tolist())
```
