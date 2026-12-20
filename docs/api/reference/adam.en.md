# jittor.optim.Adam

`class jittor.optim.Adam(params, lr, eps=1e-8, betas=(0.9, 0.999), weight_decay=0)`

<!-- implementation -->

Adam tracks a moving average of each gradient element and another of its square. The first estimates the update direction. The second estimates gradient magnitude so parameters on different scales can share one base learning rate. Create `opt = jt.optim.Adam(model.parameters(), lr=0.001)` before training and call `opt.step(loss)` for each batch.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `params` | Sequence of parameters or groups | Required | A nonempty list or tuple of `jt.Var` parameters, or a list of dictionaries with a `"params"` key. Each group can override `lr`, `eps`, `betas` and `weight_decay`. Convert an outer generator to a list first. |
| `lr` | float | Required | Base learning rate. Scales the adaptive update. Supply this value even when each group specifies its own learning rate. |
| `eps` | float | `1e-8` | Positive number added to the square root of the second moment to avoid division by zero. Increasing it reduces updates, especially for elements with a small second moment. |
| `betas` | tuple[float, float] | `(0.9, 0.999)` | Decay rates in `[0, 1)` for the first and second moments, respectively. Values closer to 1 preserve the influence of earlier gradients longer. |
| `weight_decay` | float | `0` | L2 penalty coefficient. Adds `weight_decay * p` to the gradient before estimating both moments. For decay independent of the moments, use `jt.optim.AdamW`. |

## Update rule

For a real parameter `p`, let `g` be the accumulated gradient and `(β1, β2) = betas`. The first moment `m` and second moment `v` start at zero. The first actual update of this parameter uses `t = 1`. Each operation applies element by element.

1. Include the penalty with `d = g + weight_decay * p`.
2. Update the first moment with `m = β1 * m_old + (1 - β1) * d`.
3. Update the second moment with `v = β2 * v_old + (1 - β2) * d²`.
4. Compute the bias-corrected step size `a = lr * sqrt(1 - β2**t) / (1 - β1**t)`.
5. Write back `p - a * m / (sqrt(v) + eps)`, preserving the parameter's shape and dtype.

Native Adam adds `eps` to the uncorrected `sqrt(v)`. The [Torch compatibility interface](../torch-optim.en.md) applies bias correction to the second moment before adding `eps`. With small gradients the updates can differ appreciably even with identical settings. When migrating, supply `lr` explicitly and pass `eps` and `betas` by keyword to avoid positional mix-ups.

## Returns, attributes and methods

Construction returns an `Adam` instance. `opt.lr`, `opt.eps`, `opt.betas` and `opt.weight_decay` supply defaults for groups without overrides. Each entry in `opt.param_groups` stores state in the order of `group["params"]`.

| State | Meaning |
|---|---|
| `group["m"][i]` | First moment for parameter `i`, with its shape, dtype and device. |
| `group["values"][i]` | Second moment with the same shape, dtype and device. Both buffers are initialized at construction. |
| `group["param_steps"][i]` | Number of updates to this parameter, used for bias correction. `opt.n_step` counts backward calls. |

- [`opt.step(loss=None, retain_graph=False)`](optimizer-step.en.md) updates parameters and moments, clears gradients and returns `None`. Several `opt.backward(loss)` calls followed by one `opt.step()` count as one update for each participating parameter.
- `opt.add_param_group({"params": [p]})` adds a parameter with zero moments and a zero step count. It returns `None`. A parameter cannot belong to multiple groups.
- `opt.state_dict()` returns a dictionary with hyperparameters, moments and counts. To resume, restore model weights, construct the optimizer with the original groups and order, then call `opt.load_state_dict(state)`. Restoring weights alone loses Adam's history.

## Example with a hand-calculated first step

A deliberately large `eps` makes its effect on the denominator easy to see. The gradient is `[1, -2]`, so `m = [0.5, -1]` and `v = [0.25, 1]`. On the first step `a = 0.75` and the denominators are 1 and 1.5. The first parameter element decreases by 0.375 and the second increases by 0.5.

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0, -2.0])
opt = jt.optim.Adam([p], lr=0.75, eps=0.5, betas=(0.5, 0.75))
opt.step((p * jt.array([1.0, -2.0])).sum())
group = opt.param_groups[0]
m = group["m"][0]
v = group["values"][0]
assert p.sync().location() == "cpu"
assert group["param_steps"] == [1]
assert m.tolist() == [0.5, -1.0]
assert v.tolist() == [0.25, 1.0]
assert p.tolist() == [1.625, -1.5]
print(p.tolist(), m.tolist(), v.tolist())
```

The output shows the updated parameter, first moment and second moment in order.

```text
[1.625, -1.5] [0.5, -1.0] [0.25, 1.0]
```

## Common pitfalls

- In ordinary single-process training, a parameter reached by none of the backward passes in a step keeps its previous value and update count. A computed gradient of zero still updates the moments, so past momentum may move the parameter.
- With FP16 parameters the moment buffers also use FP16, and the default `eps` can be too small to represent. If nonfinite values appear, compare against FP32 parameters and state. [Gradient scaling](grad-scaler.en.md) affects backpropagation and leaves the storage precision of optimizer state unchanged.
