# torch.Tensor.cpu

`torch.Tensor.cpu(*a, **k)`

<!-- implementation -->

Get a tensor on the CPU for further host-side tensor operations. Keep the result with `host = x.cpu()`. If the original tensor is on an accelerator, calling this method alone leaves the Python variable `x` bound to the original tensor.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `*a` | additional positional arguments | none | The current compatibility layer accepts these arguments and leaves them unused. Normally call `x.cpu()`. |
| `**k` | additional keyword arguments | none | Extra keywords, including `memory_format`, are ignored here. Request a specific layout with `x.to(device="cpu", memory_format=torch.contiguous_format)`. |

## Return value and copying

Returns a CPU `torch.Tensor` with the same shape, dtype and values. An ordinary tensor already placed explicitly on the CPU can be returned unchanged, so edits to the result may also affect the input. Use [clone](torch-tensor-clone.en.md) for independent storage.

A device transfer retains the gradient path. To disconnect it as well, use `x.detach().cpu()`. For simultaneous device and dtype conversion, see [to](torch-tensor-to.en.md).

## Example

The input is already on the CPU. Check that the result is the same tensor. A loss computed from the result accumulates gradients on the original leaf.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 2.]], device="cpu", requires_grad=True)
host = x.cpu()
assert host is x and host.sync().location() == "cpu"
assert host.device.type == "cpu" and tuple(host.shape) == (1, 2)
assert host.tolist() == [[1., 2.]]
(host * 3).sum().backward()
assert x.grad.tolist() == [[3., 3.]]
print(host.tolist(), x.grad.tolist())
```
