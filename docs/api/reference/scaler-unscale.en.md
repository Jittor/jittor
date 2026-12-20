# jittor.amp.GradScaler.unscale_

`jittor.amp.GradScaler.unscale_(optimizer)`

<!-- implementation -->

Divide accumulated gradients in place by the current scale `S` so that inspection and [norm clipping](optimizer-clip-grad-norm.en.md) use the original gradient magnitudes. If no processing is needed before the update, [`scaler.step(opt)`](scaler-step.en.md) performs this operation automatically.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `optimizer` | jt.optim.Optimizer | Required | Optimizer holding the gradients accumulated by `optimizer.backward(scaler.scale(loss))`. Use the same scaler and scale for every microbatch in this iteration. |

## Returns and side effects

Returns `None`. Each nonempty gradient tensor is processed once per call and keeps its shape and dtype. FP16 and BF16 gradients are multiplied by the reciprocal scale in FP32 and then cast back. The parameters and scale stay unchanged. A disabled scaler returns immediately.

- Call once per optimizer after the final backward pass of the iteration. Calling earlier would mix unscaled and scaled gradients during accumulation. Repeated calls divide by `S` again.
- Before division the scaler checks for infinity or NaN and records the result for this optimizer. The next `scaler.step(opt)` reuses that result and skips the division. If the check failed, `step` skips the parameter update and clears the native optimizer's gradients.
- The check covers only incoming gradients. If division or a subsequent custom operation introduces nonfinite values, `step` will not check again. Avoid zero or excessively small scales.

## Example with clipping after unscaling

Two microbatches contribute gradients of 1 and 3. The scaled gradient accumulates to `8 * (1 + 3) = 32`. Unscaling restores 4, then clipping limits the norm to 2. With a learning rate of 0.25 the parameter moves from 2 to about 1.5. The assertion allows for the small stabilizing term in the clipping denominator.

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0], dtype="float32")
opt = jt.optim.SGD([p], lr=0.25)
scaler = jt.amp.GradScaler(init_scale=8.0)
for weight in (1.0, 3.0):
    opt.backward(scaler.scale((p * weight).sum()))

assert p.opt_grad(opt).item() == 32.0
result = scaler.unscale_(opt)
assert result is None
assert p.opt_grad(opt).item() == 4.0
opt.clip_grad_norm(2.0)
assert abs(p.opt_grad(opt).item() - 2.0) < 1e-5
scaler.step(opt)
scaler.update()
assert p.sync().location() == "cpu"
assert abs(p.item() - 1.5) < 1e-5
```
