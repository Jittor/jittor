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

Follow [gradients and snapshots in a branched model](../tutorials/gradient_branches.en.md) to check how the branches update shared features.

| Task | API |
|---|---|
| Change shape | [`reshape`](reference/torch-tensor-reshape.en.md) · [`view`](reference/torch-tensor-view.en.md) · [`flatten`](reference/torch-tensor-flatten.en.md) |
| Reorder axes | [`transpose`](reference/torch-tensor-transpose.en.md) · [`permute`](reference/torch-tensor-permute.en.md) |
| Add or remove singleton axes | [`unsqueeze`](reference/torch-tensor-unsqueeze.en.md) · [`squeeze`](reference/torch-tensor-squeeze.en.md) |
| Get contiguous storage | [`contiguous`](reference/torch-tensor-contiguous.en.md) |
| Run a backward pass | [`backward`](reference/torch-backward.en.md) |
| Read values into Python or NumPy | [`item`](reference/torch-tensor-item.en.md) · [`numpy`](reference/torch-tensor-numpy.en.md) |
| Copy or change device and dtype | [`to`](reference/torch-tensor-to.en.md) · [`cpu`](reference/torch-tensor-cpu.en.md) · [`clone`](reference/torch-tensor-clone.en.md) |
| Control gradient recording | [`detach`](reference/torch-tensor-detach.en.md) · [`requires_grad_`](reference/torch-tensor-requires-grad.en.md) · [`retain_grad`](reference/torch-tensor-retain-grad.en.md) |
| Sum, product and mean | [`sum`](reference/torch-tensor-sum.en.md) · [`mean`](reference/torch-tensor-mean.en.md) |
| Extrema and indices | [`min`](reference/torch-tensor-min.en.md) · [`max`](reference/torch-tensor-max.en.md) · [`argmin`](reference/torch-tensor-argmin.en.md) · [`argmax`](reference/torch-tensor-argmax.en.md) |
| Compare over multiple axes | [`amin`](reference/torch-tensor-amin.en.md) · [`amax`](reference/torch-tensor-amax.en.md) · [`aminmax`](reference/torch-tensor-aminmax.en.md) |
| Variance and standard deviation | [`var`](reference/torch-tensor-var.en.md) · [`std`](reference/torch-tensor-std.en.md) |
| Conditions and counts | [`all`](reference/torch-tensor-all.en.md) · [`any`](reference/torch-tensor-any.en.md) · [`count_nonzero`](reference/torch-tensor-count-nonzero.en.md) |
| Log of a sum of exponentials | [`logsumexp`](reference/torch-tensor-logsumexp.en.md) |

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
reference/torch-tensor-item.en
reference/torch-tensor-numpy.en
reference/torch-tensor-to.en
reference/torch-tensor-cpu.en
reference/torch-tensor-clone.en
reference/torch-tensor-detach.en
reference/torch-tensor-requires-grad.en
reference/torch-tensor-retain-grad.en
reference/torch-tensor-sum.en
reference/torch-tensor-mean.en
reference/torch-tensor-min.en
reference/torch-tensor-max.en
reference/torch-tensor-argmin.en
reference/torch-tensor-argmax.en
reference/torch-tensor-amin.en
reference/torch-tensor-amax.en
reference/torch-tensor-aminmax.en
reference/torch-tensor-var.en
reference/torch-tensor-std.en
reference/torch-tensor-all.en
reference/torch-tensor-any.en
reference/torch-tensor-count-nonzero.en
reference/torch-tensor-logsumexp.en
```
-->

:::{apilist} torch.Tensor
:::
