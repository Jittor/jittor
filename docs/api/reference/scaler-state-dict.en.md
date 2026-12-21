# jittor.amp.GradScaler.state_dict

`jittor.amp.GradScaler.state_dict()`

<!-- implementation -->

Read the current [loss scale](grad-scaler.en.md), adjustment policy and progress toward the next growth attempt. For a training checkpoint, call this method after [`scaler.update()`](scaler-update.en.md) and save the result alongside the model and [optimizer state](optimizer-state-dict.en.md).

## Parameters

None.

## Returns and checkpoint timing

An enabled scaler returns a new dictionary containing five Python numbers. Editing the dictionary leaves the scaler unchanged, and later training leaves the returned dictionary unchanged. Reading a scale and count held on the device may synchronize execution.

| Key | Type | Meaning |
|---|---|---|
| `scale` | float | Current loss scale. After `update()`, this is the scale for the next iteration. |
| `growth_factor` | float | Multiplier applied at the growth interval. |
| `backoff_factor` | float | Multiplier applied when a gradient contains infinity or NaN. |
| `growth_interval` | int | Consecutive successful iterations needed for a growth attempt. |
| `_growth_tracker` | int | Current consecutive success count. Automatic adjustment resets it after detecting a nonfinite gradient or attempting growth. |

The dictionary omits parameters, gradients, whether gradients have been unscaled and any pending overflow flags. Saving after a skipped step but before `update()` records the scale before backoff. Loading that state cannot recover the pending adjustment. Reading the dictionary leaves the scale and pending checks intact.

A disabled scaler returns `{}`. An enabled scaler cannot load an empty dictionary with [`load_state_dict`](scaler-load-state-dict.en.md).

## Example with a snapshot taken before growth

Save the state after one successful update. The next update increases the scale from 8 to 16 and resets the count. The first dictionary still holds a scale of 8 and a count of 1.

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0], dtype="float32")
opt = jt.optim.SGD([p], lr=0.25)
scaler = jt.amp.GradScaler(init_scale=8.0, growth_interval=2)
snapshots = []
for _ in range(2):
    opt.backward(scaler.scale((p * 2.0).sum()))
    scaler.step(opt)
    scaler.update()
    snapshots.append(scaler.state_dict())

assert p.sync().location() == "cpu"
assert p.item() == 1.0
assert snapshots[0] == {
    "scale": 8.0,
    "growth_factor": 2.0,
    "backoff_factor": 0.5,
    "growth_interval": 2,
    "_growth_tracker": 1,
}
assert snapshots[1]["scale"] == 16.0
assert snapshots[1]["_growth_tracker"] == 0
assert jt.amp.GradScaler(enabled=False).state_dict() == {}
```
