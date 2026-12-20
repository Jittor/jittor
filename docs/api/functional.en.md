# jittor.nn.functional

[Contents](index.en.md) · [中文](functional.md)

Use neural network operations as functions.

Call `jittor.nn.functional` with explicit inputs. Pass weights and a bias to `linear` directly. To keep them in the model and update them during training, register a [Linear layer](reference/linear.en.md) as a child module.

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

See [attention](nn-attention.en.md) for query, key and value shapes, mask conventions and variable-length sequences.

:::{apilist} jittor.nn.functional
:::
