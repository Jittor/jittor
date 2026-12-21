# jittor.optim.AdamW

`class jittor.optim.AdamW(params, lr, eps=1e-8, betas=(0.9, 0.999), weight_decay=0, fused=None)`

<!-- implementation -->

AdamW separates weight decay from the adaptive gradient update. It estimates first and second moments from the loss gradient, multiplies the parameter by `1 - lr * weight_decay`, then subtracts the adaptive update. Native AdamW defaults to zero decay. To enable it, use a call such as `jt.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)`.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `params` | Sequence of parameters or parameter groups | Required | A nonempty list or tuple of `jt.Var` objects, or a list of dictionaries with a `"params"` key. Each group can override the settings below. Convert an outer generator to a list first. |
| `lr` | float or scalar jt.Var | Required | Base learning rate. Scales both the adaptive update and weight decay. Supply a global value even if all groups have their own learning rates. |
| `eps` | float | `1e-8` | Positive number added to the square root of the bias-corrected second moment to prevent division by zero. Increasing it reduces the size of updates for small gradients. |
| `betas` | tuple[float, float] | `(0.9, 0.999)` | Decay rates for the first and second moments, each in `[0, 1)`. Values closer to 1 retain more history. |
| `weight_decay` | float | `0` | Decoupled weight decay coefficient, usually nonnegative. To exclude biases from decay, put them in a group with `"weight_decay": 0`. |
| `fused` | bool or None | `None` | By default, try a fused update when the device, dtype, layout and learning rate permit it. `False` disables fusion and `True` requests it. If no kernel matches, the generic implementation runs. |

## Update rule

For a real parameter `p`, let `g` be the accumulated loss gradient and `(β1, β2) = betas`. The first moment `m` and second moment `v` start at zero. The counter `t` counts updates in which this parameter participates, starting at 1. All operations below are elementwise.

1. Update the first moment with `m = β1 * m_old + (1 - β1) * g`.
2. Update the second moment with `v = β2 * v_old + (1 - β2) * g²`.
3. Correct for initialization at zero using `m_hat = m / (1 - β1**t)` and `v_hat = v / (1 - β2**t)`.
4. Write back `p * (1 - lr * weight_decay) - lr * m_hat / (sqrt(v_hat) + eps)`.

Native [Adam](adam.en.md) adds the decay term to the gradient before estimating both moments and adds `eps` before bias correction of the second moment. The two optimizers can therefore differ for small gradients even with weight decay disabled.

## Returns and training state

Construction returns an `AdamW` instance. Each group starts with `m` and `values` buffers for first and second moments, respectively. Each buffer matches its parameter's shape, dtype and device. The entry `group["param_steps"][i]` counts updates for parameter `i`.

- [`opt.step(loss)`](optimizer-step.en.md) differentiates the loss, updates parameters and moments, clears gradients and returns `None`. With several calls to [`opt.backward(loss)`](optimizer-backward.en.md) followed by a single `opt.step()`, `opt.n_step` counts each backward pass while each participating parameter counts just one update.
- In ordinary single-process training, frozen parameters and parameters with no differentiable path throughout accumulation skip both the update and decay. A computed zero gradient still participates in moment updates and weight decay.
- To resume training, save [`opt.state_dict()`](optimizer-state-dict.en.md) alongside the model weights and restore moments and counts with [`opt.load_state_dict(state)`](optimizer-load-state-dict.en.md).

## Example separating decay from the adaptive update

Both elements start at 2 with gradients `[1, 0]`. Decay takes each to `2 * (1 - 0.5 * 0.25) = 1.75`. This example uses `eps = 1` for easy arithmetic. The first element has both corrected moments equal to 1, so it loses another `0.5 / (1 + 1) = 0.25`. Only decay affects the second element, whose moments both stay at zero.

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0, 2.0])
opt = jt.optim.AdamW(
    [p], lr=0.5, eps=1.0, betas=(0.5, 0.75), weight_decay=0.25
)
result = opt.step((p * jt.array([1.0, 0.0])).sum())
group = opt.param_groups[0]
m = group["m"][0]
v = group["values"][0]
assert result is None and group["param_steps"] == [1]
assert p.sync().location() == "cpu"
assert m.tolist() == [0.5, 0.0] and v.tolist() == [0.25, 0.0]
assert p.tolist() == [1.5, 1.75]
print(p.tolist(), m.tolist(), v.tolist())
```

```text
[1.5, 1.75] [0.5, 0.0] [0.25, 0.0]
```

## Common pitfalls

- When porting [Torch optimizer](../torch-optim.en.md) code, pass `lr` and `weight_decay` explicitly. Use keywords for `eps` and `betas` because their positional order differs.
- An empty outer parameter sequence or a parameter shared across groups raises `ValueError`. Duplicates within a group trigger a warning. Include each parameter only once.
- FP16 parameters also store moments in FP16, where the default `eps` may be too small to represent. Compare with FP32 parameters and state if nonfinite values appear.
