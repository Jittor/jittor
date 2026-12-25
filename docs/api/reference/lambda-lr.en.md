# jittor.optim.LambdaLR

`class jittor.optim.LambdaLR(optimizer, lr_lambda, last_epoch=-1)`

<!-- implementation -->

Control the learning rate with a custom function. For epoch `t`, return a multiplier relative to the base rate. For example, `lambda t: 0.5 ** t` halves the rate each epoch, while `lambda t: 0.5` holds it at half the base rate.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `optimizer` | `jt.optim.Optimizer` | Required | Native optimizer to schedule. Set up all parameter groups before constructing the scheduler. |
| `lr_lambda` | Callable, list or tuple | Required | One function shared across groups or one function per group in order. An incorrect length raises `ValueError`. A noncallable entry raises `TypeError`. |
| `last_epoch` | int | `-1` | Epoch before the automatic first step. For any nondefault value, every group must have `"initial_lr"` or construction raises `KeyError`. |

## Returns and stepping

Construction returns a `LambdaLR` instance. By default, the scheduler keeps each existing `"initial_lr"`, fills missing entries from the group's `"lr"` or `opt.lr`, and records them in `base_lrs` in group order. Construction immediately calls `step()`, so training starts with the epoch 0 multipliers. Passing `last_epoch=k` puts the scheduler at `k + 1` by the time construction finishes.

- `sched.step(epoch=None)` increments `last_epoch` by default. Passing `epoch` explicitly jumps directly to that epoch. Both forms write `base_lrs[i] * lr_lambdas[i](last_epoch)` to group `i`'s `"lr"` and return `None`. The global `opt.lr` stays unchanged.
- `sched.get_last_lr()` returns a copy of the list of rates last written. `sched.get_lr()` evaluates the functions again at the current epoch and returns a list. For logging, use the former to avoid extra side effects.

## Example with different schedules for two groups

Halve the weight rate every epoch and use half the bias rate only at epoch 0. After the first [SGD](sgd.en.md) update, jump to epoch 2. The next no-argument step reaches epoch 3.

```python
import jittor as jt

jt.flags.use_cuda = 0
w = jt.array([2.0])
b = jt.array([1.0])
opt = jt.optim.SGD([{"params": [w]}, {"params": [b], "lr": 0.125}], lr=0.25)
sched = jt.optim.LambdaLR(opt, [lambda t: 0.5 ** t, lambda t: 0.5 if t == 0 else 1.0])
assert sched.last_epoch == 0 and sched.get_last_lr() == [0.25, 0.0625]
opt.step((w + b).sum())
sched.step(epoch=2)
assert sched.get_last_lr() == [0.0625, 0.125]
opt.step((w + b).sum())
sched.step()
assert sched.last_epoch == 3 and sched.get_last_lr() == [0.03125, 0.125]
assert [g["lr"] for g in opt.param_groups] == sched.get_last_lr()
assert w.sync().location() == b.sync().location() == "cpu"
assert (w.item(), b.item()) == (1.6875, 0.8125)
print(w.item(), b.item())
```

The output is `1.6875 0.8125`.

## Checkpoints and compatibility

Save `opt.state_dict()` and `sched.state_dict()` separately. The scheduler dictionary excludes the optimizer and the code of regular functions and lambdas. For callable instances with a `__dict__`, it deep-copies the attributes stored there.

Rebuild the optimizer in the original group order and construct the scheduler with the same functions. Construction writes group rates, so call `opt.load_state_dict(...)` afterwards to restore the actual rates. Then call `sched.load_state_dict(...)` to restore the epoch, bases and callable state. The latter returns `None` and leaves the optimizer unchanged.

The native entry point is `jt.optim.LambdaLR`. Jittor's Torch compatibility class `torch.optim.lr_scheduler.LambdaLR` also accepts `verbose` and copies the first group's learning rate to `opt.lr`.
