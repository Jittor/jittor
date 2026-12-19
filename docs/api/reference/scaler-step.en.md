# jittor.amp.GradScaler.step

`jittor.amp.GradScaler.step(optimizer, *args, **kwargs)`

<!-- implementation -->

Check gradients and attempt a parameter update for one optimizer. Finish all backward passes for this iteration using `opt.backward(scaler.scale(loss))`, then call `scaler.step(opt)`. An infinity or NaN in the gradients causes this optimizer to skip the update.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `optimizer` | jt.optim.Optimizer | Required | Optimizer holding the accumulated gradients and responsible for updating the parameters. For clipping, call `scaler.unscale_(opt)` with the same scaler and optimizer before clipping. |
| `*args` | Positional arguments | Empty tuple | Forwarded in order to `optimizer.step`. Usually omitted for native optimizers. Passing the loss would trigger another backward pass. |
| `**kwargs` | Keyword arguments | Empty dictionary | Forwarded by name to `optimizer.step`. The optimizer determines which names it accepts. Omit `loss` here as well. |

## Returns and skipped steps

If [`unscale_`](scaler-unscale.en.md) has yet to run for this optimizer, `step` calls it automatically to check for nonfinite values before unscaling. After an explicit call, `step` reuses the recorded result. Subsequent gradient changes do not trigger a second check.

- If the check passes, calls [`optimizer.step(*args, **kwargs)`](optimizer-step.en.md) and returns its result. Native SGD and Adam also return `None` on success, so the return value cannot tell you whether the step was skipped.
- If the check fails, the native optimizer's parameters stay unchanged, the invalid gradients are cleared and the call returns `None`. This keeps the next backward pass from accumulating onto invalid values. In ordinary execution the scaler calls the optimizer's `zero_grad()` method. If a custom optimizer lacks this method, clear its gradients yourself.
- A disabled scaler calls the optimizer directly and returns its result without checking or unscaling gradients.

When several optimizers share a scaler, call `step` once for each. Each optimizer can skip independently based on its own gradients. Call [`scaler.update()`](scaler-update.en.md) once after all of them to adjust the scale.

## Example with only one skipped optimizer

Separate optimizers manage `p` and `q`. Give `p` an infinite gradient and `q` a gradient of 2. The update leaves `p` at 2 and decreases `q` by 0.5. The shared scale drops from 8 to 4 for the next iteration.

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0], dtype="float32")
q = jt.array([3.0], dtype="float32")
opt_p = jt.optim.SGD([p], lr=0.25)
opt_q = jt.optim.SGD([q], lr=0.25)
scaler = jt.amp.GradScaler(init_scale=8.0)
bad = jt.array([float("inf")], dtype="float32")
opt_p.backward(scaler.scale((p * bad).sum()))
opt_q.backward(scaler.scale((q * 2.0).sum()))
scaler.step(opt_p)
scaler.step(opt_q)
assert p.sync().location() == q.sync().location() == "cpu"
assert (p.item(), q.item()) == (2.0, 2.5)
assert p.opt_grad(opt_p).item() == 0.0
assert scaler.get_scale() == 8.0
scaler.update()
assert scaler.get_scale() == 4.0
```
