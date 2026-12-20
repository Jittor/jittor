# torch.nn.functional

[Contents](index.en.md) · [中文](torch-functional.md)

Functional layers, initialization and weight utilities.

These entries are provided by [Jittor’s Torch compatibility layer](../compatibility/torch.en.md). Support is partial. Arguments, devices and execution can differ from PyTorch.

After activating the compatibility layer, use `torch.nn.functional` to compose tensor operations in `forward`. In [the two-head example](../tutorials/shared_heads.en.md), a [Linear layer](reference/torch-linear.en.md) owns the shared projection weights, then `glu` splits the features and applies a gate.

## Choose a function by input and output

| Goal | Functions | What to check |
|---|---|---|
| Keep positives and dampen negative values | `relu`, `leaky_relu`, `prelu` | Use `leaky_relu` for a fixed negative slope. Pass a trainable parameter to `prelu` for channel-specific slopes. |
| Estimate independent label probabilities | `sigmoid`, `log_sigmoid` | Each label is independent. If the training loss expects logits, pass the scores directly. |
| Normalize competing class scores | `softmax`, `log_softmax` | Set `dim=-1` for scores with classes on the last axis of `(N, T, C)`. |
| Match vectors | `normalize`, `cosine_similarity` | Normalization retains the vector axis. Similarity removes it. |
| Compute a feature gate | `glu` | The split dimension must be even. Its size halves in the output. |
| Inspect regression errors | `l1_loss`, `mse_loss`, `huber_loss` | Inspect individual terms with `reduction='none'` before choosing how to average. |

Check the default behavior of `dropout`. Native calls default to `is_train=False`, whereas the Torch compatibility function defaults to `training=True`. In a model, pass `training=self.training` to follow the mode of the parent module. Expand “Parameters, return value and CPU example” under a function for concrete inputs, outputs and code.

## Attention and padding

The [multi-head module](reference/torch-mha.en.md) manages projections and can return per-head weights. For projected inputs use the [scaled dot-product function](reference/torch-sdpa.en.md). Their Boolean masks use opposite conventions. See [attention with padding](../tutorials/attention_padding.en.md) for a numerical comparison.

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-sdpa.en
```
-->

:::{apilist} torch.nn.functional
:::

## torch.nn.init

:::{apilist} torch.nn.init
:::

## torch.nn.utils

:::{apilist} torch.nn.utils
:::
