# torch.optim.lr_scheduler.StepLR

`class torch.optim.lr_scheduler.StepLR(optimizer, step_size, gamma=0.1, last_epoch=-1, verbose=False)`

<!-- implementation -->

Multiply the current learning rate of every optimizer parameter group by `gamma` every `step_size` scheduler calls. Typically you call `scheduler.step()` once at the end of each epoch. Calling it after each batch measures the interval in batches.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `optimizer` | torch.optim.Optimizer | Required | Optimizer to schedule. The scheduler writes directly to `"lr"` in each parameter group. |
| `step_size` | int | Required | Number of scheduler calls between learning rate changes. Use a positive integer. A value of `0` causes division by zero when checking the interval. |
| `gamma` | float | `0.1` | Multiplier at each change. Use `0.5` to halve the learning rate. |
| `last_epoch` | int | `-1` | Scheduler count before initialization. Resuming with a nonnegative value requires `"initial_lr"` in every group or construction raises `KeyError`. Construction advances the count once. |
| `verbose` | bool | `False` | The compatibility layer stores this setting. Even with `True`, the scheduler does not print learning rates. |

## Returns and counting steps

Construction returns a `StepLR` scheduler. With the defaults, `last_epoch` starts at `0` after construction and the learning rates stay at their initial values. Run `optimizer.step()` at the current rate during each epoch, then call `scheduler.step()` to set rates for the next epoch. This method returns `None`. Read the most recently set rates with `scheduler.get_last_lr()`, which returns a list in `optimizer.param_groups` order.

- `scheduler.step()` increments the count. When the new count is a positive multiple of `step_size`, each group’s current rate is multiplied by `gamma`. This includes any manual adjustments.
- `scheduler.step(epoch)` sets the count explicitly and recomputes each rate as `initial_lr * gamma ** (epoch // step_size)`, ignoring temporary changes to the current rate.
- `scheduler.state_dict()` excludes the optimizer, and `scheduler.load_state_dict()` leaves the optimizer’s learning rates unchanged. Save and restore the optimizer state alongside the scheduler state when resuming training.

## Example of halving the learning rate every two epochs

Minimize `p.sum()` using [`SGD`](torch-sgd.en.md). The gradient is always 1, so the final parameter value checks the rates actually used. At the end of epoch four, the scheduler reports the rate for epoch five.

```python
from jittor.compat.shim import activate
activate()
import torch

p = torch.tensor([1.0], device="cpu", requires_grad=True)
optimizer = torch.optim.SGD([p], lr=0.25)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
assert scheduler.last_epoch == 0
rates = []
for _ in range(4):
    rates.append(optimizer.param_groups[0]["lr"])
    optimizer.zero_grad()
    p.sum().backward()
    optimizer.step()
    scheduler.step()

assert p.sync().location() == "cpu"
assert rates == [0.25, 0.25, 0.125, 0.125]
assert p.item() == 0.25
assert scheduler.get_last_lr() == [0.0625]
print(rates)
print(scheduler.get_last_lr())
```

```text
[0.25, 0.25, 0.125, 0.125]
[0.0625]
```
