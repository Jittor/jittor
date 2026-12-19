# torch

[Contents](index.en.md) · [中文](torch.md)

Tensor construction, operations and diagnostics in the compatibility layer.

These entries are provided by [Jittor’s Torch compatibility layer](../compatibility/torch.en.md). Support is partial. Arguments, devices and execution can differ from PyTorch.

| Constructor | Arguments and return value |
| --- | --- |
| `torch.tensor(data, dtype=None, device=None)` | Creates a tensor from numbers or nested sequences. For tensor input it copies the data and drops the original gradient history. |
| `torch.as_tensor(data)` | Can return the original compatible tensor when no dtype or device conversion is needed. Make a copy before changing the data independently. |

Native code typically creates a `jt.Var` with `jt.array`. In the compatibility layer, `torch.tensor` does not track gradients by default. Set `requires_grad=True` when you need derivatives with respect to a floating-point input itself. Leave it off when training only the model parameters.

## Parameters and examples

Use `arange` to specify the step and exclude the stop value. Use `linspace` for an exact number of points spanning both ends of an interval.

Build a [confusion matrix and F1 score](../tutorials/classification_metrics.en.md) and check why averaging batch accuracies can give a biased result.

| Task | API |
|---|---|
| Create a tensor from data | [`tensor`](reference/torch-tensor.en.md) |
| Fill a given shape | [`ones`](reference/torch-ones.en.md) · [`full`](reference/torch-full.en.md) |
| Use an existing shape | [`zeros_like`](reference/torch-zeros-like.en.md) · [`ones_like`](reference/torch-ones-like.en.md) · [`full_like`](reference/torch-full-like.en.md) · [`empty_like`](reference/torch-empty-like.en.md) |
| Choose a step or a sample count | [`arange`](reference/torch-arange.en.md) · [`linspace`](reference/torch-linspace.en.md) |
| Control gradient tracking | [`no_grad`](reference/torch-no-grad.en.md) · [`enable_grad`](reference/torch-enable-grad.en.md) · [`inference_mode`](reference/torch-inference-mode.en.md) |
| Add or average values | [`sum`](reference/torch-sum.en.md) · [`mean`](reference/torch-mean.en.md) |
| Find extreme values | [`min`](reference/torch-min.en.md) · [`max`](reference/torch-max.en.md) |
| Find the indices of extreme values | [`argmin`](reference/torch-argmin.en.md) · [`argmax`](reference/torch-argmax.en.md) |
| Check Boolean conditions | [`all`](reference/torch-all.en.md) · [`any`](reference/torch-any.en.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-tensor.en
reference/torch-ones.en
reference/torch-full.en
reference/torch-zeros-like.en
reference/torch-ones-like.en
reference/torch-full-like.en
reference/torch-empty-like.en
reference/torch-arange.en
reference/torch-linspace.en
reference/torch-no-grad.en
reference/torch-enable-grad.en
reference/torch-inference-mode.en
reference/torch-sum.en
reference/torch-mean.en
reference/torch-min.en
reference/torch-max.en
reference/torch-argmin.en
reference/torch-argmax.en
reference/torch-all.en
reference/torch-any.en
```
-->

:::{apilist} torch
:::
