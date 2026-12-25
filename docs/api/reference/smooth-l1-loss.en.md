# jittor.nn.smooth_l1_loss

`jittor.nn.smooth_l1_loss(y_true, y_pred, reduction='mean', beta=1.0)`

<!-- implementation -->

Compute a smooth absolute error for regression. A quadratic penalty near zero lets the gradient shrink smoothly as predictions improve. A linear penalty for large errors keeps each outlier's gradient magnitude bounded. A common application is bounding box regression.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `y_true` | jt.Var | Required | Floating-point targets, for example box coordinates of shape `(N, 4)`. |
| `y_pred` | jt.Var | Required | Floating-point predictions with the target shape. |
| `reduction` | str | `'mean'` | `'none'` keeps individual losses, `'sum'` adds them and `'mean'` averages over all elements. |
| `beta` | float | `1.0` | Error magnitude at the transition from quadratic to linear, in the units of the predictions. Zero selects absolute error. Negative values raise `RuntimeError`. |

## Calculation and return value

Let `d = y_pred - y_true` and `a = abs(d)`. For `beta > 0`, each element contributes as follows.

| Condition | Element loss | Derivative with respect to prediction |
|---|---|---|
| `a < beta` | `0.5 * a * (a / beta)` | `d / beta` |
| `a >= beta` | `a - 0.5 * beta` | `sign(d)` |

At the boundary the loss is `beta / 2` and the slopes agree. With `beta=0`, the function uses the [L1Loss](l1.en.md) calculation directly. For a positive threshold, `nn.huber_loss` with `delta=beta` gives this result multiplied by `beta`.

Returns a `jt.Var`. The `'none'` mode preserves the input shape for per-coordinate weighting. Other modes return a single value. For `(N, 4)` the mean divides by `4 * N`. To mask invalid boxes, keep the terms, multiply by a mask of shape `(N, 1)` and divide by four times the number of valid boxes after checking it is positive.

## Example

With a threshold of 2, magnitudes 1, 2 and 4 illustrate the quadratic region, boundary and linear region. A threshold of zero recovers absolute error.

```python
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
truth = jt.zeros((1, 4))
pred = jt.array([[0., -1., 2., 4.]])
terms = nn.smooth_l1_loss(truth, pred, reduction="none", beta=2.)
loss = nn.smooth_l1_loss(truth, pred, beta=2.).sync()
assert loss.location() == "cpu"
assert terms.tolist() == [[0., 0.25, 1., 3.]]
assert loss.item() == 4.25 / 4
absolute = nn.smooth_l1_loss(truth, pred, reduction="sum", beta=0.)
assert absolute.item() == 7.
assert absolute.item() == nn.L1Loss(reduction="sum")(pred, truth).item()
```
