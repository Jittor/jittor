# jittor.amp.GradScaler.scale

`jittor.amp.GradScaler.scale(outputs)`

<!-- implementation -->

Multiply the loss by the current scale `S` before [backpropagation](optimizer-backward.en.md). Differentiating `S * loss` with respect to a parameter `p` amplifies the gradient by the same factor, reducing the risk of underflow for small FP16 gradients. Log the original loss because the scaled value changes with `S`.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `outputs` | jt.Var or iterable | Required | Usually a scalar FP32 loss. A list, tuple or generator of floating-point tensors also works. Keep the loss tensor attached to its graph. Calling `loss.item()` would give a Python number. |

## Returns and precision

For a floating-point tensor, returns a product with the same shape and dtype and leaves the input unchanged. Lists and tuples retain their type and are scaled recursively. Other iterables produce a generator that scales each element on demand. Consume it before [changing the scale](scaler-update.en.md). An enabled scaler raises `ValueError` for a plain number. A disabled scaler returns `outputs` unchanged.

The default scale of 65536 exceeds the largest finite FP16 value, 65504. In ordinary execution, a scale above that limit with an FP16 loss triggers a `RuntimeWarning`. Even a smaller scale can cause the product to overflow. Compute the loss in FP32 or call `loss.float32()` on a finite loss first. Casting cannot recover a value that has already overflowed.

`scale` leaves the scale unchanged and performs no gradient checks. Use the same scale for all microbatches in an accumulation window, then call [`scaler.step(opt)`](scaler-step.en.md) once to unscale gradients and attempt the parameter update.

## Example with two losses

At `p = 2`, the losses `p²` and `3p` have gradients 4 and 3. Scaling both by 8 and adding them gives a gradient of 56. The parameter update uses the original gradient of 7.

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0], dtype="float32")
opt = jt.optim.SGD([p], lr=0.125)
scaler = jt.amp.GradScaler(init_scale=8.0)
losses = ((p * p).sum(), (3.0 * p).sum())
scaled = scaler.scale(losses)
assert isinstance(scaled, tuple)
assert [v.item() for v in scaled] == [32.0, 48.0]
opt.backward(scaled[0] + scaled[1])
assert p.opt_grad(opt).item() == 56.0
scaler.step(opt)
scaler.update()
assert p.sync().location() == "cpu"
assert p.item() == 1.125
```
