# torch.nn

[Contents](index.en.md) · [中文](torch-nn.md)

Layers, model parameters and hooks.

These entries are provided by [Jittor’s Torch compatibility layer](../compatibility/torch.en.md). Support is partial. Arguments, devices and execution can differ from PyTorch.

| API | Arguments and return value |
| --- | --- |
| `Linear(in_features, out_features, bias=True)` | Returns a linear layer. Its input must have final dimension `in_features`. The output replaces that dimension with `out_features` and preserves all others. Set `bias=False` to omit the bias. |
| `model.parameters(recurse=True)` | Returns an iterable of parameters, including child modules’ parameters by default. Pass it to an [optimizer](torch-optim.en.md). |
| `model.eval()` | Returns the model itself and switches it and its children to evaluation mode. Gradient tracking stays enabled unless you disable it, for example with `torch.no_grad()` during inference. |

Native Jittor modules typically implement `execute`. When subclassing `torch.nn.Module`, implement `forward`. Call either kind of module as `model(x)` so that registered hooks run.

## Parameters and examples

The [loss tutorial](../tutorials/choosing_a_loss.en.md) compares target shapes, weighting and gradients using the native API.

| Task | API |
|---|---|
| Linear layer | [`Linear`](reference/torch-linear.en.md) |
| Classification losses | [`CrossEntropyLoss`](reference/torch-cross-entropy-loss.en.md) · [`NLLLoss`](reference/torch-nll-loss.en.md) · [`BCEWithLogitsLoss`](reference/torch-bce-with-logits-loss.en.md) |
| Regression losses | [`L1Loss`](reference/torch-l1-loss.en.md) · [`MSELoss`](reference/torch-mse-loss.en.md) · [`SmoothL1Loss`](reference/torch-smooth-l1-loss.en.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-linear.en
reference/torch-cross-entropy-loss.en
reference/torch-nll-loss.en
reference/torch-bce-with-logits-loss.en
reference/torch-l1-loss.en
reference/torch-mse-loss.en
reference/torch-smooth-l1-loss.en
```
-->

:::{apilist} torch.nn
:::

## torch.nn.Module

:::{apilist} torch.nn.Module
:::
