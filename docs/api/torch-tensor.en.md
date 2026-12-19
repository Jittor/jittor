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

## Parameters and examples

To swap axes, use `transpose` or `permute`. To split or combine dimensions while preserving the logical element order, use `reshape`. Require a shared view with `view` when a copy would change the intended behavior.

Try [splitting and merging attention heads](../tutorials/torch_tensor_layout.en.md) to see how two tensors of the same shape can have different values at the same position.

| Task | API |
|---|---|
| Change shape | [`reshape`](reference/torch-tensor-reshape.en.md) · [`view`](reference/torch-tensor-view.en.md) · [`flatten`](reference/torch-tensor-flatten.en.md) |
| Reorder axes | [`transpose`](reference/torch-tensor-transpose.en.md) · [`permute`](reference/torch-tensor-permute.en.md) |
| Add or remove singleton axes | [`unsqueeze`](reference/torch-tensor-unsqueeze.en.md) · [`squeeze`](reference/torch-tensor-squeeze.en.md) |
| Get contiguous storage | [`contiguous`](reference/torch-tensor-contiguous.en.md) |
| Run a backward pass | [`backward`](reference/torch-backward.en.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-tensor-reshape.en
reference/torch-tensor-view.en
reference/torch-tensor-flatten.en
reference/torch-tensor-transpose.en
reference/torch-tensor-permute.en
reference/torch-tensor-unsqueeze.en
reference/torch-tensor-squeeze.en
reference/torch-tensor-contiguous.en
reference/torch-backward.en
```
-->

:::{apilist} torch.Tensor
:::
