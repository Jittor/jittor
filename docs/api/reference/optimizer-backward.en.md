# jittor.optim.Optimizer.backward

`jittor.optim.Optimizer.backward(loss, retain_graph=False)`

<!-- implementation -->

Compute loss gradients for trainable parameters in the optimizer and add them to their gradient buffers. Parameter values stay unchanged. Call `opt.backward(loss)` to split a large batch into microbatches or to inspect and clip gradients before applying them with one [`opt.step()`](optimizer-step.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `loss` | jt.Var | Required | Floating-point loss tensor connected to the parameters by differentiable paths. A multi-element loss is differentiated as the sum of its elements. Use `.mean()` explicitly for an average. Keep the tensor itself because the Python number returned by `.item()` cannot be differentiated. |
| `retain_graph` | bool | `False` | Keep the forward graph for another backward pass through it. By default, nodes can be released once they are no longer needed. |

## Returns and accumulation

Returns `None`. The first backward pass, including the first after [clearing gradients](optimizer-zero-grad.en.md), writes fresh gradients. Later calls add gradients of matching shapes element by element. Each successful backward pass increments `opt.n_step` by one. In default execution outside graph capture, a standalone `backward` synchronizes the accumulated gradients so intermediates from earlier microbatches can be released.

- Read `p.opt_grad(opt)` after differentiation and before the update to inspect parameter `p`'s current gradient. Use `.tolist()` to keep a record of the values. For gradients that can themselves be differentiated, use [`jt.grad`](grad.en.md). Optimizer gradient buffers are detached.
- With a separate forward pass per microbatch, each pass can release its graph. If two losses share a forward result, call `opt.backward(a, retain_graph=True)` and then `opt.backward(b)`. If only the total gradient matters, `opt.backward(a + b)` also works.
- After accumulating all gradients, optionally [clip them](optimizer-clip-grad-norm.en.md) and call `opt.step()`. Passing `loss` again would trigger another backward pass, which can count a batch twice or fail if the graph has been released.

## Example with unequal microbatch sizes

Fit `p = 2` to three targets by computing the gradient of the mean squared error in two batches. The first two examples have gradients 4 and 2 and the last has gradient 6. Divide each batch's sum of squared errors by the total number of examples, 3. The two backward passes give `(4 + 2 + 6) / 3 = 4`.

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0])
opt = jt.optim.Optimizer([p], lr=0.25)
for targets in ([0.0, 1.0], [-1.0]):
    error = p - jt.array(targets)
    result = opt.backward((error * error).sum() / 3)
    assert result is None

g = p.opt_grad(opt)
assert g.sync().location() == "cpu"
grad = g.item()
assert abs(grad - 4.0) < 1e-6
assert p.item() == 2.0 and opt.n_step == 2
opt.step()
assert abs(p.item() - 1.0) < 1e-6
print(opt.n_step, round(grad, 4), round(p.item(), 4))
```

```text
2 4.0 1.0
```

If each microbatch loss is already a mean, multiply it by that microbatch's share of the examples, `n_i / N`, before calling `backward`. Giving both means a weight of 0.5 would give each example in the smaller batch more influence.

## Diagnosing missing gradients

In ordinary single-process training, a trainable parameter with no differentiable path to the loss triggers a warning by default. Call `backward` inside `with jt.runtime.scope(missing_grad_error=1):` to turn the warning into an error. Check for the wrong parameter object, `detach()` or conversion to NumPy in the forward pass. A derivative of zero and a missing gradient have different consequences. [AdamW](adamw.en.md) skips decay for a parameter that no microbatch reached during this round.
