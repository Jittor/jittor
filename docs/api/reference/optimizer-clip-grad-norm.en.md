# jittor.optim.Optimizer.clip_grad_norm

`jittor.optim.Optimizer.clip_grad_norm(max_norm, norm_type=2)`

<!-- implementation -->

Treat gradients across all parameter groups as one vector and scale large gradients by a common factor. This limits the total norm while preserving the ratios between gradient components. Finish all [`backward`](optimizer-backward.en.md) calls for the update, clip once, then call [`opt.step()`](optimizer-step.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `max_norm` | float or int | Required | Upper bound on the total norm. Use a finite nonnegative number. Zero scales finite gradients to zero. A negative value can reverse the gradients because the method does not check the lower bound. |
| `norm_type` | int | `2` | `2` selects the square root of the sum of squared components. `1` selects the sum of absolute values. Only these two norms are supported. |

## Returns and calculation

Returns `None`. The method writes back the scaled gradients, preserving their shapes and dtypes. Parameter values, momentum and step counts stay unchanged. To log gradients before clipping, read `p.opt_grad(opt).tolist()` first.

Consider real gradients matching the shape and device of their trainable parameters. Let `N` be the norm of the vector formed by flattening and concatenating them. Each gradient is multiplied by `min(1, max_norm / (N + 1e-6))`. The `1e-6` prevents division by zero and can make the clipped norm slightly smaller than the limit. The method returns immediately if no gradients are available or the buffers are untouched since being cleared.

## Example with a single limit across two groups

The gradients of `w` and `b` are 3 and 4. The global L2 norm is 5, so a limit of 2.5 roughly halves both gradients. With a learning rate of 0.5, the updated values of `w` and `b` are about 1.25 and 3.

```python
import jittor as jt

jt.flags.use_cuda = 0
w = jt.array([2.0])
b = jt.array([4.0])
opt = jt.optim.Optimizer([{"params": [w]}, {"params": [b]}], lr=0.5)
opt.backward((3 * w + 4 * b).sum())
result = opt.clip_grad_norm(2.5)
assert result is None
gw = w.opt_grad(opt).item()
gb = b.opt_grad(opt).item()
assert abs(gw - 1.5) < 1e-6 and abs(gb - 2.0) < 1e-6
opt.step()
assert w.sync().location() == b.sync().location() == "cpu"
assert abs(w.item() - 1.25) < 1e-6 and abs(b.item() - 3.0) < 1e-6
print(round(gw, 4), round(gb, 4), round(w.item(), 4), round(b.item(), 4))
```

```text
1.5 2.0 1.25 3.0
```

## Common pitfalls

- Clipping each microbatch separately changes the sum of gradients. To limit the mean gradient for the entire batch, weight the losses by sample count and accumulate before clipping.
- With [loss scaling](grad-scaler.en.md), call `scaler.unscale_(opt)` once after all backward passes, clip, then call `scaler.step(opt)` and `scaler.update()`. Clipping scaled gradients directly makes the effective limit too small.
- Clipping cannot repair NaNs or infinities. Check the loss and numerical precision if gradients become nonfinite. Clipping limits the current loss gradient. Momentum, weight decay and adaptive scaling still affect the final parameter change.
