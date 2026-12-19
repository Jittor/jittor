# jittor.lr_scheduler.CosineAnnealingLR

`class jittor.lr_scheduler.CosineAnnealingLR(optimizer, T_max, eta_min=0, last_epoch=-1)`

<!-- implementation -->

Move each group's learning rate smoothly from its base value to `eta_min` along a cosine curve. For a single decrease, end the schedule at the minimum. Further calls raise the rate again.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `optimizer` | `jt.optim.Optimizer` | Required | Optimizer that supplies parameter groups and base rates. |
| `T_max` | int | Required | Steps from epoch 0 to `eta_min`. A nonpositive value raises `ValueError`. |
| `eta_min` | float | `0` | Common target. For annealing, keep it at or below every group's base rate. |
| `last_epoch` | int | `-1` | Epoch before the first call. A nonnegative value gives each group's `"initial_lr"` priority as its base. |

## Returns and curve

Construction returns a `CosineAnnealingLR` instance and records `base_lrs` without stepping. `sched.step()` increments `last_epoch`, writes the new rates and returns `None`. For the updated epoch `t` and a group's base rate `b`, the learning rate is

`eta_min + (b - eta_min) * (1 + cos(pi * t / T_max)) / 2`.

By default, the first call reaches `t=0`, call `T_max + 1` reaches the target and `t=2 * T_max` brings the rate back to its base. `sched.get_lr()` returns a list calculated at the current `last_epoch` without advancing. Immediately after default construction it evaluates the formula at `-1`. Manual rate edits leave the recorded bases unchanged.

Each group normally starts from its own `"lr"` or the shared `opt.lr`. At update time a newly appended group uses `"initial_lr"` if present, otherwise its current rate. Give each group an explicit `"lr"` for independent curves. Groups sharing `opt.lr` receive the largest candidate among them.

## Example passing the minimum

After each [SGD](sgd.en.md) update, print the epoch and the rate for the next update.

```python
import math
import jittor as jt

jt.flags.use_cuda = 0
w = jt.array([2.0])
opt = jt.optim.SGD([w], lr=0.25)
sched = jt.lr_scheduler.CosineAnnealingLR(opt, T_max=2, eta_min=0.125)
assert sched.last_epoch == -1
for t, expected in enumerate([0.25, 0.1875, 0.125, 0.1875, 0.25]):
    opt.step(w.sum())
    sched.step()
    assert sched.last_epoch == t and math.isclose(opt.lr, expected)
    print(t, round(opt.lr, 4))
assert w.sync().location() == "cpu"
assert math.isclose(w.item(), 1.0)
```

```text
0 0.25
1 0.1875
2 0.125
3 0.1875
4 0.25
```

## Checkpoints and compatibility

Save `state_dict()` for both objects. Keep the original group order, restore the optimizer with `opt.load_state_dict(...)`, then use `sched.load_state_dict(...)` to restore the bases and epoch. The latter returns `None` and leaves optimizer rates unchanged. If resuming with just a nonnegative `last_epoch`, supply the original `"initial_lr"` for each group or the decayed rates become the new bases.

Native `step()` takes no explicit epoch and the scheduler has no `get_last_lr()`. Jittor's Torch compatibility class `torch.optim.lr_scheduler.CosineAnnealingLR` steps during construction and accepts `step(epoch)`.
