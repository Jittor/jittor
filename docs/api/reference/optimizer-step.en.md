# jittor.optim.Optimizer.step

`jittor.optim.Optimizer.step(loss=None, retain_graph=False)`

<!-- implementation -->

Update the parameters managed by the optimizer, then clear gradients. For one update per batch, call `opt.step(loss)`. To inspect gradients, clip them or combine several microbatches, compute the gradients first and finish with a single call to `opt.step()`.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `loss` | jt.Var or None | `None` | Floating-point loss tensor, usually scalar. When supplied, its gradient is added to previously accumulated gradients. Omit it to use only the accumulated gradients. A tensor with multiple elements is differentiated as their sum. Use `.mean()` explicitly for an average. |
| `retain_graph` | bool | `False` | Keep the graph after this backward pass. For separate backward passes through a shared forward result, retain the graph until the final pass. Has no effect when `loss=None` because no backward pass runs. |

## Returns and side effects

Returns `None`. Existing parameter objects receive the new values and keep their shapes and dtypes. To log the loss before the update, read `loss.item()` separately. Reading a value may trigger computation and synchronization under lazy execution.

The base class `jt.optim.Optimizer(params, lr)` uses `p ← p - lr * g`, where `g` has the shape of parameter `p` and any group learning rate overrides the global `lr`. Frozen parameters stay unchanged. [SGD](sgd.en.md) and [Adam](adam.en.md) use the same calling convention with their own update rules and momentum or moment history.

| Goal | Call sequence |
|---|---|
| Process a batch | `opt.step(loss)` differentiates the loss, updates parameters and clears gradients. |
| Inspect or clip gradients | Call `opt.backward(loss)`, inspect `p.opt_grad(opt)`, optionally call `opt.clip_grad_norm(1.0)`, then call `opt.step()`. |
| Differentiate two losses sharing one forward pass | Call `opt.backward(loss_a, retain_graph=True)`, then `opt.backward(loss_b)`, then `opt.step()`. If only the sum of the gradients matters, use `opt.step(loss_a + loss_b)`. |
| Discard accumulated gradients | `opt.zero_grad()` clears gradients while keeping the parameters and optimizer history. |
| Use dynamic loss scaling | Call `opt.backward(scaler.scale(loss))`, then [`scaler.step(opt)`](grad-scaler.en.md), then `scaler.update()`. |

`opt.param_groups` stores parameters and gradients by group. For a record of gradient values, read `p.opt_grad(opt).tolist()` before `step()`. A reference to the gradient tensor may show zeros once the step clears it. `opt.n_step` counts backward passes, so one update can increment this counter several times.

## Example with two backward passes and one update

Start with `p = 2` and target values 0 and 1. The squared errors have gradients 4 and 2 with respect to `p`. Dividing each loss by 2 before accumulation gives a mean gradient of 3. At a learning rate of 0.25, one update gives `2 - 0.25 * 3 = 1.25`.

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0])
opt = jt.optim.Optimizer([p], lr=0.25)
for target in (0.0, 1.0):
    error = p - target
    opt.backward((error * error).mean() / 2)

grad = p.opt_grad(opt).item()
assert grad == 3.0 and p.item() == 2.0
result = opt.step()
assert result is None
assert p.sync().location() == "cpu"
assert p.item() == 1.25
assert p.opt_grad(opt).item() == 0.0
print(grad, p.item(), p.opt_grad(opt).item())
```

```text
3.0 1.25 0.0
```

For microbatches of different sizes, multiply each microbatch mean loss by `n_i / N`. Here `n_i` is the number of examples in microbatch `i` and `N` is the actual number of examples in the update. This gives a smaller final microbatch its correct weight.

## Common pitfalls

- Calling `opt.step(loss)` after `opt.backward(loss)` attempts another backward pass. A freed graph can cause an error. A retained graph allows the same gradient to be counted twice.
- Avoid extra `opt.step()` calls without fresh gradients. Before the first backward pass there are no gradients to apply. After a previous step the buffers may contain zeros, so momentum or weight decay can still move parameters.
- Gradient accumulation works with a fresh forward pass per microbatch. It does not require keeping the previous microbatch's graph. If several losses share a graph, finish all backward passes before modifying the parameters.
- The [Torch compatibility interface](../torch-optim.en.md) typically uses `loss.backward()` and leaves gradient clearing to the caller. The native `step` method takes a loss tensor as its first argument and does not accept a closure.
