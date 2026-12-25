# torch.optim

[Contents](index.en.md) · [中文](torch-optim.md)

Optimizers and learning rate schedules.

These entries are provided by [Jittor’s Torch compatibility layer](../compatibility/torch.en.md). Support is partial. Arguments, devices and execution can differ from PyTorch.

| API | Arguments and return value |
| --- | --- |
| `SGD(params, lr=0.001, momentum=0)` | Returns an optimizer. Typically pass `model.parameters()` as `params`. The learning rate `lr` controls step size and `momentum` controls how much of the previous update direction carries over. |
| `optimizer.zero_grad(set_to_none=True)` | Sets gradients to `None` by default. Pass `False` to fill existing gradients with zeros. |
| `lr_scheduler.StepLR(optimizer, step_size, gamma=0.1)` | Returns a scheduler. If you call `scheduler.step()` once at the end of each epoch, it multiplies each parameter group’s learning rate by `gamma` every `step_size` epochs. Read the list of rates with `scheduler.get_last_lr()`. |

Native `optimizer.step(loss)` can compute gradients and update parameters together. In a typical compatibility loop, clear the old gradients, call `loss.backward()`, then call `optimizer.step()`. The final call updates parameters from the accumulated gradients without taking the loss again.

- Optimizers: [SGD](reference/torch-sgd.en.md) · [Adam](reference/torch-adam.en.md) · [AdamW](reference/torch-adamw.en.md)
- Training loop: [zero_grad](reference/torch-zero-grad.en.md) · [StepLR](reference/torch-step-lr.en.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-sgd.en
reference/torch-adam.en
reference/torch-adamw.en
reference/torch-zero-grad.en
reference/torch-step-lr.en
```
-->

:::{apilist} torch.optim
:::

## torch.optim.Optimizer

:::{apilist} torch.optim.Optimizer
:::

## torch.optim.lr_scheduler

:::{apilist} torch.optim.lr_scheduler
:::
