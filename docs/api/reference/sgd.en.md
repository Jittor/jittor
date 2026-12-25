# jittor.optim.SGD

`class jittor.optim.SGD(params, lr, momentum=0, weight_decay=0, dampening=0, nesterov=False, fused=None, torch_math=False, maximize=False)`

<!-- implementation -->

Update model parameters with stochastic gradient descent. Create `opt = jt.optim.SGD(model.parameters(), lr=0.01)` once, then call `opt.step(loss)` for each batch. If gradients fluctuate from batch to batch, `momentum` carries some of the previous direction forward. Recreating the optimizer inside the loop discards this history.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `params` | Sequence of parameters or groups | Required | A nonempty list or tuple of `jt.Var` parameters, or a list of dictionaries with a `"params"` key. Groups can override settings such as the learning rate. |
| `lr` | float | Required | Learning rate. Scales the distance traveled along the update direction. Supply a global value even if every group overrides it. |
| `momentum` | float | `0` | Fraction of the previous momentum to keep, typically in `[0, 1)`. Setting it to `0` suspends buffer reads and writes. Re-enabling momentum resumes from the saved buffer. |
| `weight_decay` | float | `0` | L2 penalty coefficient. Adds `weight_decay * p` to the gradient before computing momentum. To exclude biases, place them in a separate group with a value of `0`. |
| `dampening` | float | `0` | Weights the incoming gradient by `1 - dampening` starting with each parameter's second momentum update. Has no effect without momentum. |
| `nesterov` | bool | `False` | Uses the Nesterov direction, typically with positive momentum and zero dampening. With no momentum the update is plain gradient descent. |
| `fused` | bool or None | `None` | Automatically selects a fused kernel for the backend, dtype and layout. `False` disables fusion and `True` requests it. With `maximize=True`, only kernels that explicitly support maximization qualify, including CPU FP32 and FP64 and CUDA FP32. If no kernel qualifies, SGD uses the general implementation. |
| `torch_math` | bool | `False` | Controls rounding in the general CUDA FP16 and BF16 update. With `True`, scaled additions use FP32 before rounding back to the original precision. This leaves the Torch compatibility mode unchanged. |
| `maximize` | bool | `False` | Minimize by default. With `True`, negate the objective gradient before adding weight decay, so decay still pulls parameters toward zero. |

## Update rule

Let `p` be the current parameter, `g` the accumulated loss gradient and `μ = momentum`. The gradient has the same shape as the parameter. The following operations apply element by element.

1. Set `d = g + weight_decay * p`. For maximization, replace `g` with `-g`.
2. If `μ = 0`, use `u = d` directly. Otherwise, set `v = d` the first time this parameter uses momentum. On subsequent updates set `v = μ * v_old + (1 - dampening) * d`.
3. With momentum, use `u = v` for the regular update or `u = d + μ * v` for Nesterov. Both use the newly computed `v`.
4. Write back `p - lr * u`, preserving the parameter's shape and dtype.

## Returns, attributes and methods

Construction returns an `SGD` instance. `opt.lr` is the global learning rate. An explicit `"lr"` in an entry of `opt.param_groups` takes precedence. `group["values"][i]` stores the momentum for parameter `i`, initialized to zeros with its shape, dtype and device. `group["momentum_initialized"][i]` records whether the parameter has used momentum.

- [`opt.step(loss=None, retain_graph=False)`](optimizer-step.en.md) updates parameters, clears gradients and returns `None`. To accumulate gradients, call `opt.backward(loss)` several times, then `opt.step()` once.
- `opt.add_param_group({"params": [p], "lr": 0.001})` adds a parameter and initializes its momentum. It returns `None`.
- `opt.state_dict()` returns a dictionary with parameter groups and momentum state. To resume, load model weights, construct the optimizer with the same grouping and order, then restore optimizer state with `opt.load_state_dict(state)`.

## Example with separate learning rates

For an input of 1, a linear model predicts `w + b`. Minimize this output directly to make each update easy to check. Both gradients are 1. Momentum starts at 1 and reaches `0.5 * 1 + 0.75 * 1 = 1.25` on the second step. The bias group uses half the learning rate of the weight group.

```python
import jittor as jt

jt.flags.use_cuda = 0
w = jt.array([2.0])
b = jt.array([1.0])
opt = jt.optim.SGD(
    [{"params": [w]}, {"params": [b], "lr": 0.125}],
    lr=0.25, momentum=0.5, dampening=0.25,
)
for expected in [(1.75, 0.875), (1.4375, 0.71875)]:
    opt.step((w + b).sum())
    assert w.sync().location() == b.sync().location() == "cpu"
    assert (w.item(), b.item()) == expected
    print(w.item(), b.item())
```

Each line prints the weight followed by the bias.

```text
1.75 0.875
1.4375 0.71875
```

## Common pitfalls

- The outer `params` sequence needs a length and integer indexing. Wrap a generator in `list(...)`. An empty sequence or the same parameter across groups raises `ValueError`. Duplicates within one group trigger a warning.
- In ordinary single-process training, SGD skips a parameter, including its decay and momentum, if no backward pass in this step reaches it through a differentiable path. A computed gradient of zero can still lead to an update through momentum or decay.
- When migrating from [Torch optimizers](../torch-optim.en.md), pass `weight_decay` and `dampening` by keyword because their positions differ. Native optimizers handle differentiation and gradient clearing. For adaptive per-element updates, see [Adam](adam.en.md).
