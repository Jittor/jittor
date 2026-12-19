# jittor.optim

[Contents](index.en.md) · [中文](optim.md)

Update parameters, clear gradients and schedule learning rates.

The [quickstart](../getting-started/quickstart.en.md) trains a linear model with `SGD`. Pass the model parameters as `params` and the learning rate as `lr`. The native calls below modify parameters or gradients and return `None`.

| Goal | Call | Effect on gradients and parameters |
| --- | --- | --- |
| Update after each batch | `optimizer.step(loss)` | Differentiate the batch loss, update parameters and clear gradients. |
| Accumulate across batches | `optimizer.backward(loss)` | Call once per batch to add gradients to the current total without updating parameters. |
| Apply accumulated gradients | `optimizer.step()` | Update parameters and clear gradients. Omit the loss to avoid differentiating it again. |
| Discard pending gradients | `optimizer.zero_grad()` | Clear gradients without changing parameters. |

In native training the optimizer runs backpropagation. Call `loss.backward()` on the loss tensor when [training with the Torch compatibility API](../compatibility/torch.en.md).

Detailed reference: [jittor.optim.SGD](reference/sgd.en.md) · [jittor.optim.Adam](reference/adam.en.md) · [jittor.optim.Optimizer.step](reference/optimizer-step.en.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/sgd.en
reference/adam.en
reference/optimizer-step.en
```
-->

:::{autopublicmodule} jittor.optim
:::

## jittor.optim.Optimizer

:::{apilist} jittor.optim.Optimizer
:::

## jittor.lr_scheduler

:::{autopublicmodule} jittor.lr_scheduler
:::
