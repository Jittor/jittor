# jittor.amp.GradScaler.load_state_dict

`jittor.amp.GradScaler.load_state_dict(state_dict)`

<!-- implementation -->

Restore the loss scale, adjustment policy and consecutive success count from a checkpoint. Recreating a scaler with only its old scale starts the count at zero and changes when growth occurs. To continue the original schedule, call this method after restoring the model and [optimizer](optimizer-load-state-dict.en.md) and before the next [`scale`](scaler-scale.en.md) call.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `state_dict` | dict | Required | Complete dictionary exported by an enabled scaler with [`state_dict()`](scaler-state-dict.en.md) after `update()`. The method converts `scale`, `growth_factor` and `backoff_factor` to float, and `growth_interval` and `_growth_tracker` to int. |

## Returns and state changes

Returns `None`. A successful load replaces all five values and preserves the scaler's enabled flag. It clears the device state, pending overflow records and per-optimizer markers for unscaled gradients. Existing optimizer gradients stay untouched. Loading during accumulation can cause those gradients to be unscaled by the wrong factor.

- An enabled scaler raises `RuntimeError` for an empty dictionary. A disabled scaler saves an empty dictionary. To start using loss scaling from such a checkpoint, keep the initial settings of a new scaler.
- A missing required key in a nonempty dictionary raises `KeyError`. Some fields might already have changed. Keep all five keys, including the leading underscore in `_growth_tracker`.
- A disabled destination scaler ignores the load request and `get_scale()` still returns `1.0`.

## Example with one successful iteration left before growth

To isolate the scaler, keep the same parameter and optimizer and recreate only the scaler between iterations. The checkpoint records the first success in a two-iteration growth interval. After restoring, one more successful iteration multiplies the scale by 3, taking it from 8 to 24.

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0], dtype="float32")
opt = jt.optim.SGD([p], lr=0.25)
scaler = jt.amp.GradScaler(init_scale=8.0, growth_factor=3.0, growth_interval=2)
opt.backward(scaler.scale((p * 2.0).sum()))
scaler.step(opt)
scaler.update()
saved = scaler.state_dict()
assert saved["_growth_tracker"] == 1

restored = jt.amp.GradScaler()
result = restored.load_state_dict(saved)
assert result is None and restored.state_dict() == saved
opt.backward(restored.scale((p * 2.0).sum()))
restored.step(opt)
restored.update()
assert p.sync().location() == "cpu"
assert p.item() == 1.0
assert restored.get_scale() == 24.0
assert restored.state_dict()["_growth_tracker"] == 0
```

## Restoring state during graph replay

If a step created with `jt.capture_step` already uses this scaler, call `run.invalidate()` on that runner before loading a checkpoint or manually replacing the scale. A captured graph can still hold the old device state. The next call will capture the step again. When starting a fresh process, load the scaler before capturing. Normal per-step `update()` calls without a new scale do not require invalidation.
