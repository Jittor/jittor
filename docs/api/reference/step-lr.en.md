# jittor.lr_scheduler.StepLR

`class jittor.lr_scheduler.StepLR(optimizer, step_size, gamma=0.1, last_epoch=-1)`

<!-- implementation -->

Multiply each group's current learning rate by `gamma` at regular intervals. For an epoch with several batches, finish all [SGD](sgd.en.md) updates before calling `sched.step()` once. The new rates apply to the next optimizer update.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `optimizer` | `jt.optim.Optimizer` | Required | Optimizer whose learning rates will change. |
| `step_size` | int | Required | Interval in scheduler calls. Use a positive integer. Zero raises `ZeroDivisionError` when the scheduler takes the remainder. |
| `gamma` | float | `0.1` | Multiplier at each adjustment. Use `0.5` to halve the rates. |
| `last_epoch` | int | `-1` | Fixed offset. A negative value skips decay on the first call. A nonnegative value shifts the interval test below. |

## Returns and counting rules

Construction returns a `StepLR` instance with `cur_epoch = 0` and makes no call to `step()`. Number the calls starting at `n = 1`.

- For `last_epoch < 0`, decay when `n > 1` and `n` is divisible by `step_size`. Even with `step_size=1`, the first call leaves rates unchanged.
- For `last_epoch >= 0`, decay whenever `n + last_epoch` is divisible by `step_size`. Earlier adjustments are skipped. To decay on every call starting with the first, use `step_size=1, last_epoch=0`.

`sched.get_lr()` returns a list of the next rates in group order without advancing the counter. `sched.step()` writes those rates, increments `cur_epoch` and returns `None`. Groups with an explicit `"lr"` receive individual updates. Other groups share `opt.lr`, which is scaled once. The next calculation includes manual edits and newly added groups.

## Example with a reduction after two epochs

Both gradients are 1. The first two epochs use the original rates. The third uses half those rates.

```python
import jittor as jt

jt.flags.use_cuda = 0
w = jt.array([2.0])
b = jt.array([1.0])
opt = jt.optim.SGD([{"params": [w]}, {"params": [b], "lr": 0.125}], lr=0.25)
sched = jt.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
assert sched.cur_epoch == 0
for expected in [(0.25, 0.125), (0.125, 0.0625), (0.125, 0.0625)]:
    opt.step((w + b).sum())
    assert sched.get_lr() == list(expected)
    sched.step()
    assert (opt.lr, opt.param_groups[1]["lr"]) == expected
assert sched.cur_epoch == 3 and sched.last_epoch == -1
assert w.sync().location() == b.sync().location() == "cpu"
assert (w.item(), b.item()) == (1.375, 0.6875)
print(w.item(), b.item())
```

The output is `1.375 0.6875`.

## Checkpoints and compatibility

Save both `opt.state_dict()` and `sched.state_dict()`. The scheduler dictionary stores the counter, offset and configuration and excludes the optimizer. After restoring the model, rebuild both objects in the same group order. Use `opt.load_state_dict(...)` to recover the current rates, then `sched.load_state_dict(...)` to restore the counter. The latter returns `None` and leaves optimizer rates unchanged.

Native `step()` takes no explicit epoch and the scheduler has no `get_last_lr()`. Jittor's Torch compatibility class `torch.optim.lr_scheduler.StepLR` steps during construction and accepts `step(epoch)`. With the default offset and `step_size=1`, it decays on the first manual call.
