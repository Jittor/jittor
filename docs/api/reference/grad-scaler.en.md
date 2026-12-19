# jittor.amp.GradScaler

`class jittor.amp.GradScaler(init_scale=2.0 ** 16, growth_factor=2.0, backoff_factor=0.5, growth_interval=2000, enabled=True)`

<!-- implementation -->

Small gradients can underflow to zero during FP16 backpropagation. `GradScaler` multiplies the loss by a scale `S` before differentiation, amplifying gradients by the same factor. Dividing gradients by `S` before the parameter update preserves the intended learning rate. If a scaled gradient contains infinity or NaN, the scaler skips that optimizer's update and reduces the scale for the next iteration.

The scaler handles loss and gradient scaling. [Mixed precision settings](../amp.en.md) determine which operations run at lower precision. BF16 has the same exponent range as FP32 and usually needs no loss scaling. Create one scaler for a training run and reuse it across iterations.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `init_scale` | float | `2.0 ** 16` | Initial scale, 65536 by default. Choose a finite positive value. If many early steps are skipped, check the loss dtype and consider a smaller scale. |
| `growth_factor` | float | `2.0` | Multiply the scale by this value after enough consecutive iterations with finite gradients. Typically greater than 1. |
| `backoff_factor` | float | `0.5` | Multiply the scale by this value after detecting nonfinite gradients and reset the success count. Typically between 0 and 1. The scale can fall below 1. |
| `growth_interval` | int | `2000` | Number of consecutive successful iterations before increasing the scale. Use a positive integer. Each automatic `update()` counts as one iteration. |
| `enabled` | bool | `True` | With `False`, `scale` returns its input, `step` calls the optimizer directly, and `unscale_` and `update` perform no scaling or checks. |

## Returns and training sequence

Construction returns a `GradScaler` instance. The following methods appear in the order used during one iteration.

### `scale(outputs)`

Returns `outputs * S`. A floating-point `jt.Var` keeps its shape. A scalar FP32 loss is recommended. Lists and tuples retain their type with each element scaled. Other iterables produce a generator. Passing a plain number to an enabled scaler raises `ValueError`.

Scaling an FP16 loss directly with the native interface can overflow because the default scale of 65536 exceeds the largest finite FP16 value of 65504. Prefer computing the loss in FP32, or use `opt.backward(scaler.scale(loss.float32()))` for a finite loss. A later cast cannot recover a value that already overflowed in the forward pass.

### `unscale_(optimizer)`

Checks the scaled gradients for nonfinite values, then divides them by `S` in place, preserving gradient shapes and dtypes. Returns `None`. The check happens before division. For clipping, call `scaler.unscale_(opt)` once after all gradient accumulation, then `opt.clip_grad_norm(1.0)`. Repeated calls divide the gradients again. Omit this method if the unscaled gradients need no inspection or clipping.

### `step(optimizer, *args, **kwargs)`

Calls `unscale_` automatically if needed. When the checks pass, it calls `optimizer.step(*args, **kwargs)` and returns the result. A nonfinite gradient causes it to skip that optimizer's update, clear the affected gradients with `zero_grad()` and return `None`. Native [SGD](sgd.en.md) and [Adam](adam.en.md) also return `None` on success, so the return value cannot distinguish a skipped step.

Use `scaler.step(opt)` in a native training loop. `opt.backward(...)` has already differentiated the loss, so leave it out of the arguments to `step`.

### `update(new_scale=None)`

Chooses the next scale and returns `None`. A nonfinite gradient detected by any optimizer reduces the scale and resets the consecutive success count. Otherwise, the count advances by one. Reaching `growth_interval` triggers a growth attempt and resets the count. If the larger scale exceeds the finite FP32 range, the old scale stays in effect. Supply a number or a single-element `jt.Var` to set the next scale explicitly.

- When accumulating gradients over microbatches, use the same scale for every backward pass. Unscale, step and update the scale only after the final backward pass.
- When several optimizers share a scaler, call `scaler.step(opt)` for each optimizer, then `scaler.update()` once. Each optimizer can skip independently, so a scale decrease indicates that at least one optimizer detected a nonfinite gradient.

## Inspecting, adjusting and saving state

| Method | Result |
|---|---|
| `is_enabled()`, `get_scale()` | Return the enabled flag and current scale, respectively. A disabled scaler reports `1.0`. Reading the scale from the device may synchronize execution. |
| `get_growth_factor()`, `set_growth_factor(new_factor)` | Read or set the multiplier for growth. |
| `get_backoff_factor()`, `set_backoff_factor(new_factor)` | Read or set the multiplier after a nonfinite gradient. |
| `get_growth_interval()`, `set_growth_interval(new_interval)` | Read or set the growth interval. |
| `state_dict()` | Returns a dictionary with `scale`, `growth_factor`, `backoff_factor`, `growth_interval` and `_growth_tracker`. Returns `{}` when disabled. |
| `load_state_dict(state_dict)` | Restores the scale, policy and consecutive success count. Returns `None`. An enabled scaler raises `RuntimeError` on an empty dictionary. A disabled scaler ignores the call. |

Save this state alongside model and optimizer state after `update()`. When migrating from [Torch AMP](../torch-amp.en.md), the first native constructor argument is `init_scale` and there is no device argument. A skipped step clears gradients in the native interface. The Torch compatibility interface leaves gradient clearing to the caller.

## Example with a skipped step and recovery

This CPU example uses FP32 to test the scaling policy in isolation. The loss `p * c` has gradient `c`. The second iteration sets `c` to infinity deliberately. All other iterations have a gradient of 2, so successful updates should decrease `p` by `0.125 * 2 = 0.25` regardless of the scale.

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0], dtype="float32")
opt = jt.optim.SGD([p], lr=0.125)
scaler = jt.amp.GradScaler(init_scale=8.0, growth_interval=2)
history = []
for c in (2.0, float("inf"), 2.0, 2.0):
    loss = (p * jt.array([c], dtype="float32")).sum()
    opt.backward(scaler.scale(loss.float32()))
    scaler.step(opt)
    scaler.update()
    assert p.sync().location() == "cpu"
    history.append((p.item(), scaler.get_scale()))
    print(*history[-1])

assert history == [(1.75, 8.0), (1.75, 4.0), (1.5, 4.0), (1.25, 8.0)]
```

Each line shows the updated parameter and the scale for the next iteration. In the second iteration the parameter stays at 1.75 and the scale drops from 8 to 4. Two more successful iterations bring it back to 8.

```text
1.75 8.0
1.75 4.0
1.5 4.0
1.25 8.0
```
