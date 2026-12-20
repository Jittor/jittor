# jittor.optim.Optimizer.zero_grad

`jittor.optim.Optimizer.zero_grad()`

<!-- implementation -->

Discard accumulated gradients in every parameter group of this optimizer. To abandon an update, for example after finding a bad training example, call `opt.zero_grad()` and start over with the next forward pass. Native [`opt.step()`](optimizer-step.en.md) clears gradients automatically after applying an update.

## Parameters

This method takes no arguments. The native method does not accept `set_to_none`.

## Returns and side effects

Returns `None`. Existing gradient buffers become zero tensors of the same shape, dtype and device. The optimizer also clears its record of missing gradients for this round. The next [`backward`](optimizer-backward.en.md) starts a new accumulation.

| When called | Result |
|---|---|
| Before the first backward pass | Safe to call. Clearing does not allocate missing gradient buffers. Looking up a gradient with `p.opt_grad(opt)` at this point can raise `RuntimeError`. |
| After one or more `backward` calls | All accumulated contributions are cleared. For a record of the values, call `p.opt_grad(opt).tolist()` first. A reference to the gradient tensor may show zeros later. |
| After `step` | Clearing again leaves the parameter update intact. The optimizer can reuse untouched zero buffers. |

Parameter values, learning rates, [SGD](sgd.en.md) momentum, [Adam](adam.en.md) moments and all counters are preserved. To start with fresh optimizer history, construct a new optimizer for the current parameters.

## Example of discarding a gradient while keeping momentum

The first step has a gradient and momentum of 2 and moves the parameter from 3 to 2.5. The second backward pass produces 8, which we discard. The next update uses only the fresh gradient of 1 and the previous momentum, giving `0.5 * 2 + 1 = 2`. The parameter decreases by another 0.5.

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([3.0])
opt = jt.optim.SGD([p], lr=0.25, momentum=0.5)
opt.step((2 * p).sum())
assert p.sync().item() == 2.5
opt.backward((8 * p).sum())
discarded = p.opt_grad(opt).item()
result = opt.zero_grad()
assert result is None and discarded == 8.0
assert p.opt_grad(opt).item() == 0.0
assert p.item() == 2.5 and opt.n_step == 2
assert opt.param_groups[0]["values"][0].item() == 2.0

opt.step(p.sum())
assert p.sync().location() == "cpu"
assert p.item() == 2.0 and p.opt_grad(opt).item() == 0.0
print(discarded, p.item(), opt.n_step)
```

```text
8.0 2.0 3
```

## Common pitfalls

- When combining microbatches, calling `zero_grad()` in the middle discards the contributions of earlier microbatches. Apply the update after the last backward pass.
- To skip an update, clear the gradients and move straight to the next batch. Calling `step()` immediately after clearing can still move parameters through momentum or weight decay.
- When porting code from [Torch optimizers](../torch-optim.en.md), remember that the native optimizer owns the accumulated gradients. Two optimizers managing the same parameter still have separate gradient buffers.
