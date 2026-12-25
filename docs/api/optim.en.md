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

- Optimizers: [SGD](reference/sgd.en.md) · [Adam](reference/adam.en.md) · [AdamW](reference/adamw.en.md)
- Gradients and updates: [backward](reference/optimizer-backward.en.md) · [clip_grad_norm](reference/optimizer-clip-grad-norm.en.md) · [step](reference/optimizer-step.en.md) · [zero_grad](reference/optimizer-zero-grad.en.md)
- Training state: [state_dict](reference/optimizer-state-dict.en.md) · [load_state_dict](reference/optimizer-load-state-dict.en.md)
- Learning rate: [StepLR](reference/step-lr.en.md) · [MultiStepLR](reference/multi-step-lr.en.md) · [ExponentialLR](reference/exponential-lr.en.md) · [CosineAnnealingLR](reference/cosine-annealing-lr.en.md) · [LambdaLR](reference/lambda-lr.en.md)

[Uneven batches and gradient clipping](../tutorials/gradient_accumulation.en.md) · [Resume a schedule](../tutorials/schedule_resume.en.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/sgd.en
reference/adam.en
reference/adamw.en
reference/optimizer-backward.en
reference/optimizer-clip-grad-norm.en
reference/optimizer-step.en
reference/optimizer-zero-grad.en
reference/optimizer-state-dict.en
reference/optimizer-load-state-dict.en
reference/step-lr.en
reference/multi-step-lr.en
reference/exponential-lr.en
reference/cosine-annealing-lr.en
reference/lambda-lr.en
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
