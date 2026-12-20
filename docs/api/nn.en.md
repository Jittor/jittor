# jittor.nn

[Contents](index.en.md) · [中文](nn.md)

Create layers and manage model state.

| API | Arguments and result | Common distinctions |
| --- | --- | --- |
| `nn.Module` | Define the inputs and return value in your subclass’s `execute` method. Call `model(x)` to obtain the result. | Calling the instance runs registered forward hooks. Subclasses in Torch compatibility mode define `forward`. |
| `nn.Linear(in_features, out_features, bias=True)` | Returns a layer mapping the last input dimension from `in_features` to `out_features`. | The weight shape is `(out_features, in_features)`. Set `bias=False` to omit the bias. |
| `model.parameters()` | Returns a list of parameters for the optimizer, including child modules by default. | Use `named_parameters()` to get parameter names as well. |
| `model.eval()` and `model.train()` | Switch the model and its children to evaluation or training mode and return the model itself. | `eval()` changes dropout and batch normalization. Use `jt.no_grad()` separately to disable gradient recording for inference. |

The [quickstart](../getting-started/quickstart.en.md) passes four single-feature samples through `nn.Linear(1, 1)`. Both input and output have shape `(4, 1)`.

## Parameters and examples

The [loss tutorial](../tutorials/choosing_a_loss.en.md) compares target shapes, weighting and gradients using the native API. For streaming inference, see [carrying a recurrent state](../tutorials/recurrent_states.en.md).

| Task | API |
|---|---|
| Layers and containers | [`Linear`](reference/linear.en.md) · [`Conv`](reference/conv.en.md) · [`Embedding`](reference/embedding.en.md) · [`Sequential`](reference/sequential.en.md) |
| Activation and regularization | [`ReLU`](reference/relu.en.md) · [`Dropout`](reference/dropout.en.md) |
| Normalization | [`BatchNorm`](reference/batch-norm.en.md) · [`LayerNorm`](reference/layer-norm.en.md) |
| Recurrent layers | [`RNN`](reference/rnn.en.md) · [`GRU`](reference/gru.en.md) · [`LSTM`](reference/lstm.en.md) |
| Single steps | [`RNNCell`](reference/rnn-cell.en.md) · [`GRUCell`](reference/gru-cell.en.md) · [`LSTMCell`](reference/lstm-cell.en.md) |
| Single-label classification | [`CrossEntropyLoss`](reference/cross-entropy-loss.en.md) · [`cross_entropy_loss`](reference/cross-entropy-function.en.md) · [`nll_loss`](reference/nll-loss.en.md) |
| Binary and multi-label classification | [`BCEWithLogitsLoss`](reference/bce-with-logits.en.md) · [`BCELoss`](reference/bce.en.md) |
| Regression losses | [`MSELoss`](reference/mse-loss.en.md) · [`L1Loss`](reference/l1.en.md) · [`smooth_l1_loss`](reference/smooth-l1-loss.en.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/linear.en
reference/conv.en
reference/embedding.en
reference/sequential.en
reference/relu.en
reference/dropout.en
reference/batch-norm.en
reference/layer-norm.en
reference/rnn.en
reference/gru.en
reference/lstm.en
reference/rnn-cell.en
reference/gru-cell.en
reference/lstm-cell.en
reference/cross-entropy-loss.en
reference/cross-entropy-function.en
reference/nll-loss.en
reference/bce-with-logits.en
reference/bce.en
reference/mse-loss.en
reference/l1.en
reference/smooth-l1-loss.en
```
-->

See [attention](nn-attention.en.md) for query, key and value shapes, mask conventions and variable-length sequences.

:::{autopublicmodule} jittor.nn
:::

## jittor.Module

Follow [the inference snapshot tutorial](../tutorials/inference_snapshot.en.md) to check which tensors survive a save and restore.

| Task | API |
|---|---|
| Inspect child modules | [`modules`](reference/module-modules.en.md) · [`named_modules`](reference/module-named-modules.en.md) |
| Select parameters to optimize | [`parameters`](reference/module-parameters.en.md) · [`named_parameters`](reference/module-named-parameters.en.md) |
| Manage running statistics | [`register_buffer`](reference/module-register-buffer.en.md) · [`named_buffers`](reference/module-named-buffers.en.md) |
| Change training mode | [`train`](reference/module-train.en.md) · [`eval`](reference/module-eval.en.md) |
| Export and restore state | [`state_dict`](reference/module-state-dict.en.md) · [`load_state_dict`](reference/module-load-state-dict.en.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/module-modules.en
reference/module-named-modules.en
reference/module-parameters.en
reference/module-named-parameters.en
reference/module-register-buffer.en
reference/module-named-buffers.en
reference/module-train.en
reference/module-eval.en
reference/module-state-dict.en
reference/module-load-state-dict.en
```
-->

:::{apilist} jittor.Module
:::
