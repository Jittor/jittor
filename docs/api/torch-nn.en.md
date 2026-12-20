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

## Layers and containers

| Task | API |
|---|---|
| Convolution and embedding | [`Conv2d`](reference/torch-conv2d.en.md) · [`Embedding`](reference/torch-embedding.en.md) |
| Normalization and regularization | [`BatchNorm2d`](reference/torch-batch-norm2d.en.md) · [`LayerNorm`](reference/torch-layer-norm.en.md) · [`Dropout`](reference/torch-dropout.en.md) |
| Organize layers | [`Sequential`](reference/torch-sequential.en.md) · [`ModuleList`](reference/torch-module-list.en.md) · [`ModuleDict`](reference/torch-module-dict.en.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-conv2d.en
reference/torch-embedding.en
reference/torch-batch-norm2d.en
reference/torch-layer-norm.en
reference/torch-dropout.en
reference/torch-sequential.en
reference/torch-module-list.en
reference/torch-module-dict.en
```
-->

## Attention and padding

The [multi-head module](reference/torch-mha.en.md) manages projections and can return per-head weights. For projected inputs use the [scaled dot-product function](reference/torch-sdpa.en.md). Their Boolean masks use opposite conventions. See [attention with padding](../tutorials/attention_padding.en.md) for a numerical comparison.

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-mha.en
```
-->

:::{apilist} torch.nn
:::

## torch.nn.Module

See [the shared feature model](../tutorials/shared_heads.en.md) for an example with two named heads and a shared projection.

| Task | API |
|---|---|
| Inspect child modules | [`modules`](reference/torch-module-modules.en.md) · [`named_modules`](reference/torch-module-named-modules.en.md) |
| Select parameters to optimize | [`parameters`](reference/torch-module-parameters.en.md) · [`named_parameters`](reference/torch-module-named-parameters.en.md) |
| Manage running statistics | [`register_buffer`](reference/torch-module-register-buffer.en.md) · [`named_buffers`](reference/torch-module-named-buffers.en.md) |
| Change training mode | [`train`](reference/torch-module-train.en.md) · [`eval`](reference/torch-module-eval.en.md) |
| Export and restore state | [`state_dict`](reference/torch-module-state-dict.en.md) · [`load_state_dict`](reference/torch-module-load-state-dict.en.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-module-modules.en
reference/torch-module-named-modules.en
reference/torch-module-parameters.en
reference/torch-module-named-parameters.en
reference/torch-module-register-buffer.en
reference/torch-module-named-buffers.en
reference/torch-module-train.en
reference/torch-module-eval.en
reference/torch-module-state-dict.en
reference/torch-module-load-state-dict.en
```
-->

:::{apilist} torch.nn.Module
:::
