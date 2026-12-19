# torch.amp.GradScaler

`class torch.amp.GradScaler(device='cuda', init_scale=65536.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2000, enabled=True)`

<!-- implementation -->

Multiply the loss before backward to reduce the risk of small gradients underflowing in low precision. Divide gradients by the same scale before updating parameters. Create one scaler outside the training loop so it can adapt the scale over successive iterations.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `device` | str or torch.device | `'cuda'` | Device type for the scaler. Pass `"cpu"` for CPU training. This leaves the model and inputs in place. A numeric first argument selects the legacy signature and supplies the initial scale. |
| `init_scale` | float | `65536.0` | Initial multiplier. Choose a positive value. The first tensor scaling operation represents it in FP32. |
| `growth_factor` | float | `2.0` | Multiplier applied after a run of successful iterations. Must exceed 1 when enabled. |
| `backoff_factor` | float | `0.5` | Multiplier applied after a nonfinite gradient. Choose a positive value below 1. The enabled scaler checks the upper bound. |
| `growth_interval` | int | `2000` | Consecutive update rounds with finite gradients required before increasing the scale. Use a positive integer. |
| `enabled` | bool | `True` | When disabled, `scale` returns its input unchanged, `step` calls the optimizer directly and `get_scale()` returns `1.0`. |

## Return value and call order

Returns a scaler. [`torch.amp.autocast`](torch-autocast.en.md) controls forward precision separately.

1. Accumulate scaled gradients with `scaler.scale(loss).backward()`. A zero-dimensional FP16 or BF16 loss is promoted to FP32 first. Keep the same scale across all microbatches in an accumulation window.
2. To clip or inspect the actual gradients, call `scaler.unscale_(optimizer)` once after accumulation. Otherwise `scaler.step(optimizer)` handles this automatically. Keep parameters in FP32 because this implementation rejects unscaling FP16 gradients.
3. Call `scaler.step(optimizer)` once per optimizer. A NaN or infinity skips that optimizer's update. Checks run per optimizer. The ordinary scaler does not synchronize overflow decisions across processes.
4. Call `scaler.update()` once after all optimizers. A nonfinite gradient from any optimizer reduces the scale and resets the growth counter. Clear gradients before the next round of accumulation, even after a skipped step.

## Example — Check one SGD update

The squared loss has gradient 4 at a parameter value of 2. Scaling by 8 gives 32. SGD uses the restored gradient with a learning rate of 0.25 to update the parameter to 1.

```python
from jittor.compat.shim import activate
activate()
import torch

p = torch.nn.Parameter(torch.tensor([2.], dtype=torch.float32, device="cpu"))
opt = torch.optim.SGD([p], lr=0.25)
scaler = torch.amp.GradScaler("cpu", init_scale=8.0, growth_interval=1)
opt.zero_grad()
loss = (p * p).sum()
scaler.scale(loss).backward()
assert p.grad.item() == 32.0
scaler.unscale_(opt)
assert p.grad.item() == 4.0
scaler.step(opt)
scaler.update()
assert p.sync().location() == "cpu"
assert p.item() == 1.0
assert scaler.get_scale() == 16.0
```
