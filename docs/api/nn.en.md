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

Detailed reference: [jittor.nn.Linear](reference/linear.en.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/linear.en
```
-->

:::{autopublicmodule} jittor.nn
:::

## jittor.Module

:::{apilist} jittor.Module
:::
