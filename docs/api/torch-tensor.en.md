# torch.Tensor

[Contents](index.en.md) · [中文](torch-tensor.md)

Compatible tensor methods and storage interfaces.

These entries are provided by [Jittor’s Torch compatibility layer](../compatibility/torch.en.md). Support is partial. Arguments, devices and execution can differ from PyTorch.

| Method | Arguments and return value |
| --- | --- |
| `x.to(device=device, dtype=dtype)` | Returns a tensor on the requested device with the requested dtype. Use the return value. It may be the original object when no conversion is needed. |
| `x.detach()` | Returns a tensor that does not track gradients. Use it to separate statistics from the gradient computation. |
| `x.item()` | Reads a single-element tensor as a Python scalar. Reading a device result may wait for computation to finish. |

Native `jt.grad(loss, x)` returns the gradient directly. In the compatibility layer, `loss.backward()` returns `None` and accumulates gradients in `.grad` on participating leaf tensors that require gradients. For a multi-element output, pass an upstream gradient of the same shape as the output via the `gradient` argument to `backward`.

Detailed reference: [torch.Tensor.backward](reference/torch-backward.en.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-backward.en
```
-->

:::{apilist} torch.Tensor
:::
