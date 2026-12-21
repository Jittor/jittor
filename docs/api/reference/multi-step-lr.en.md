# jittor.lr_scheduler.MultiStepLR

`class jittor.lr_scheduler.MultiStepLR(optimizer, milestones=(), gamma=0.1, last_epoch=-1)`

<!-- implementation -->

Multiply each group's current learning rate by `gamma` at selected epochs. Use `milestones` for uneven intervals or [StepLR](step-lr.en.md) for regular intervals.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `optimizer` | `jt.optim.Optimizer` | Required | Optimizer whose learning rates will change. |
| `milestones` | Iterable of integers | `()` | Epoch indices starting at 0. Construction converts them to a list. Order is immaterial, duplicates count once and an empty sequence leaves rates unchanged. |
| `gamma` | float | `0.1` | Multiplier for each distinct milestone. |
| `last_epoch` | int | `-1` | Epoch before the first call. A nonnegative value enables a catch-up calculation on the first update. |

## Returns and stepping

Construction returns a `MultiStepLR` instance and leaves the optimizer unchanged. `sched.step()` increments `last_epoch`, updates rates for the new epoch and returns `None`. With defaults the first call reaches epoch 0, so milestone 0 applies then. If you step at the end of each epoch, milestone 1 takes effect at the end of the second epoch.

During normal stepping, a milestone scales rates once. Each group with its own `"lr"` reads and updates that value. The remaining groups share `opt.lr`, which is scaled once. The next step takes newly added groups and manual edits into account.

`sched.get_lr()` returns a list of rates calculated for the **current** `last_epoch` without advancing or writing anything. Calling it just after reaching a milestone includes the factor again in the calculation. To inspect the rates used for training, read `[g.get("lr", opt.lr) for g in opt.param_groups]`.

## Example with a repeated milestone

Update the parameter once per epoch, then print the scheduler epoch and the next training rate. Epoch 1 halves the rate once.

```python
import jittor as jt

jt.flags.use_cuda = 0
w = jt.array([2.0])
opt = jt.optim.SGD([w], lr=0.25)
sched = jt.lr_scheduler.MultiStepLR(opt, milestones=[1, 1, 3], gamma=0.5)
assert sched.last_epoch == -1
for epoch, expected in enumerate([0.25, 0.125, 0.125, 0.0625]):
    opt.step(w.sum())
    sched.step()
    assert sched.last_epoch == epoch and opt.lr == expected
    print(epoch, opt.lr)
assert w.sync().location() == "cpu"
assert w.item() == 1.25
```

```text
0 0.25
1 0.125
2 0.125
3 0.0625
```

## Checkpoints and compatibility

If the optimizer still holds the starting rates, setting `last_epoch=k` with `k >= 0` makes the first `step()` apply every distinct milestone in `[0, k + 1]`. For example, `k=2` with milestones `[1, 1, 3]` gives a first multiplier of `gamma ** 2`.

For an optimizer with decayed rates, save `state_dict()` for both objects. Rebuild them in the original group order, then call `opt.load_state_dict(...)` followed by `sched.load_state_dict(...)`. The latter restores the epoch and catch-up state, returns `None` and leaves the optimizer unchanged. Passing only the completed epoch can apply earlier reductions twice.

Native `step()` takes no explicit epoch and the scheduler has no `get_last_lr()`. Jittor's Torch compatibility class `torch.optim.lr_scheduler.MultiStepLR` steps during construction, accepts `step(epoch)` and counts each occurrence of a repeated milestone.
