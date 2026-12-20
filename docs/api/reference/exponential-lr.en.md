# jittor.lr_scheduler.ExponentialLR

`class jittor.lr_scheduler.ExponentialLR(optimizer, gamma, last_epoch=-1)`

<!-- implementation -->

Adjust learning rates by a constant ratio. The scheduler computes each target from the starting rate and the current epoch. To keep manual edits as the starting point for further decay, consider [StepLR](step-lr.en.md) with `step_size=1`.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `optimizer` | `jt.optim.Optimizer` | Required | Optimizer that supplies parameter groups and starting rates. |
| `gamma` | float | Required | Ratio between consecutive epochs. Use `0 < gamma < 1` for decay, `1` to keep the base rates or a value above `1` for growth. |
| `last_epoch` | int | `-1` | Epoch before the first call. Set it to `0` to multiply by `gamma` on the first call. |

## Returns and stepping

Construction returns an `ExponentialLR` instance without calling `step()`. `base_lrs` records rates in group order at construction, using each group's `"lr"` or falling back to `opt.lr`. It ignores `"initial_lr"`. Set up all groups first. Groups added later have no corresponding base, though those sharing the global rate still follow its changes.

`sched.step()` increments `last_epoch`, writes `base_lr * gamma ** last_epoch` for each group and returns `None`. Groups sharing `opt.lr` need just one write. By default the first call reaches epoch 0 and writes the base rates. The second call applies `gamma`.

`sched.get_lr()` returns a list of rates computed at the current epoch without advancing it. Immediately after default construction the exponent is `-1`, which raises `ZeroDivisionError` for `gamma=0`. To inspect the actual rates, use `[g.get("lr", opt.lr) for g in opt.param_groups]`.

## Example of a manual edit before stepping

Call the scheduler after each [SGD](sgd.en.md) update. Even after setting the rate to `0.75` just before the second step, the scheduler computes `0.125` from the base of `0.25`.

```python
import jittor as jt

jt.flags.use_cuda = 0
w = jt.array([2.0])
opt = jt.optim.SGD([w], lr=0.25)
sched = jt.lr_scheduler.ExponentialLR(opt, gamma=0.5)
assert sched.last_epoch == -1 and sched.base_lrs == [0.25]
for t, expected in enumerate([0.25, 0.125, 0.0625]):
    opt.step(w.sum())
    if t == 1:
        opt.lr = 0.75
    sched.step()
    assert sched.last_epoch == t and opt.lr == expected
    print(t, opt.lr)
assert w.sync().location() == "cpu"
assert w.item() == 1.375
```

```text
0 0.25
1 0.125
2 0.0625
```

## Checkpoints and compatibility

Save `opt.state_dict()` and `sched.state_dict()` separately. Rebuild both objects in the original group order, restore the current rates with `opt.load_state_dict(...)`, then restore the bases, ratio and epoch with `sched.load_state_dict(...)`. The latter returns `None` and leaves the optimizer unchanged. Reconstructing from a decayed optimizer and a nonnegative `last_epoch` alone applies previous reductions again.

Native `step()` takes no explicit epoch and the scheduler has no `get_last_lr()`. Jittor's Torch compatibility class `torch.optim.lr_scheduler.ExponentialLR` steps during construction and accepts `step(epoch)`. After epoch 0 its ordinary no-argument steps multiply the current rates by `gamma`.
