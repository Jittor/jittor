# jittor.amp.GradScaler.update

`jittor.amp.GradScaler.update(new_scale=None)`

<!-- implementation -->

Choose the loss scale for the next iteration from the recorded gradient checks. Call once after [`scaler.step(opt)`](scaler-step.en.md) for every optimizer, including iterations where an overflow caused a skipped step.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `new_scale` | number, single-element jt.Var or None | `None` | `None` selects the automatic policy. Supply a number to set the next scale directly. Choose a finite positive value. A tensor is read with `.item()`, which may synchronize execution. |

## Returns and state changes

Returns `None`. An enabled scaler clears the per-optimizer check records for this iteration. Read the new scale with `scaler.get_scale()`. A disabled scaler ignores the call and `get_scale()` always returns `1.0`.

| Case | Scale | Consecutive success count |
|---|---|---|
| Automatic, any optimizer detected infinity or NaN | Multiply by `backoff_factor`. The result can fall below 1. | Reset to zero. |
| Automatic, no nonfinite gradients detected | Keep the current scale until the count reaches `growth_interval`, then multiply by `growth_factor`. Keep the old scale if the product is nonfinite in FP32. | Increment by one. Reset at the interval even if the scale could not grow. |
| Explicit `new_scale` | Use the supplied value and skip automatic adjustment for this iteration. | Leave unchanged. |

`update` uses recorded results and performs no gradient checks itself. In ordinary execution, an extra automatic call can advance the count even without a gradient check. Avoid calling it between backward passes during accumulation because the microbatches could end up using different scales.

## Example with a manual scale and a preserved count

Configure the scale to double after two successful automatic updates. The first iteration brings the count to 1. Setting the scale to 4 manually in the second iteration leaves the count at 1. The third iteration triggers growth and an infinite gradient in the fourth halves the scale again.

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0], dtype="float32")
opt = jt.optim.SGD([p], lr=0.25)
scaler = jt.amp.GradScaler(init_scale=8.0, growth_interval=2)
history = []
for weight, override in [(1.0, None), (1.0, 4.0), (1.0, None), (float("inf"), None)]:
    loss = (p * jt.array([weight], dtype="float32")).sum()
    opt.backward(scaler.scale(loss))
    scaler.step(opt)
    scaler.update(new_scale=override)
    state = scaler.state_dict()
    history.append((state["scale"], state["_growth_tracker"]))

assert p.sync().location() == "cpu"
assert p.item() == 1.25
assert history == [(8.0, 1), (4.0, 1), (8.0, 0), (4.0, 0)]
```

## Restoring state during graph replay

If a step created with `jt.capture_step` already uses this scaler, call `run.invalidate()` on that runner before loading a checkpoint or manually replacing the scale. A captured graph can still hold the old device state. The next call will capture the step again. When starting a fresh process, load the scaler before capturing. Normal per-step `update()` calls without a new scale do not require invalidation.
