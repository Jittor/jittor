# jittor.nn.BCELoss

`class jittor.nn.BCELoss(weight=None, size_average=None, reduce=None, reduction='mean')`

<!-- implementation -->

Compute binary cross entropy from predicted probabilities for binary classification or independent labels. For a model that emits raw scores, use [BCEWithLogitsLoss](bce-with-logits.en.md) directly to avoid losing precision when large scores round to probabilities of zero or one.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `weight` | jt.Var or None | `None` | Multiplier for each loss term. Use a shape that broadcasts to the prediction shape. For `(N, C)`, use `(N, 1)` per sample or `(C,)` per label. |
| `size_average` | bool or None | `None` | Legacy option. When reducing, `False` selects a sum and `True` selects a mean. |
| `reduce` | bool or None | `None` | Legacy option. `False` preserves individual terms and takes priority over `size_average`. |
| `reduction` | str | `'mean'` | `'none'` keeps weighted terms, `'sum'` adds them and `'mean'` divides their sum by the element count. Applies only when both legacy options are `None`. |

## Calling the module and return value

`criterion(output, target)` accepts matching floating-point tensors and returns a `jt.Var`. Keep both predicted probabilities `p` and targets `t` in `[0, 1]`. A target can be 0, 1 or a soft label such as `0.8`. Each loss is `-w * (t * log(p) + (1 - t) * log(1 - p))` with `w = 1` by default. The `'none'` result has the input shape. The other modes return a single value.

## Weights and boundary values

- The denominator for `'mean'` counts zero-weight elements. To normalize by total weight, use `'sum'` and divide by the sum of the broadcast weights after checking it is nonzero.
- Setting either legacy option makes the other default to `True` if omitted. For example, passing only `reduce=True` alongside `reduction='sum'` selects the mean.
- The forward pass floors both logarithms at `-100`. Predicting 0 for a target of 1 incurs an unweighted loss of 100. The derivative with respect to the probability uses `(p - t) / max(p * (1 - p), 1e-12)` before weighting and reduction. It can still be large near the endpoints.

## Example

The weights are 2, 1 and 0. The mean still counts all three positions. A separate check covers the log floor at both endpoints.

```python
import math
import numpy as np
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
p = jt.array([0.5, 0.75, 0.25])
target = jt.array([1., 0., 1.])
w = jt.array([2., 1., 0.])
terms = nn.BCELoss(weight=w, reduction="none")(p, target)
loss = nn.BCELoss(weight=w)(p, target).sync()
assert loss.location() == "cpu"
np.testing.assert_allclose(terms.numpy(), [2 * math.log(2), math.log(4), 0], atol=1e-6)
assert abs(loss.item() - 4 * math.log(2) / 3) < 1e-6
ends = nn.BCELoss(reduction="none")(jt.array([0., 1.]), jt.array([1., 0.]))
np.testing.assert_allclose(ends.numpy(), [100., 100.], atol=1e-5)
```
