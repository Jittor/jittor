# jittor.nn.BCEWithLogitsLoss

`class jittor.nn.BCEWithLogitsLoss(weight=None, pos_weight=None, size_average=True, reduction=None)`

<!-- implementation -->

Compute binary cross entropy directly from raw scores. Each position represents an independent decision, as in multilabel classification or binary segmentation. Feed logits from the last layer. If you have already applied sigmoid, use [BCELoss](bce.en.md) to avoid treating probabilities as scores again.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `weight` | jt.Var or None | `None` | Scales the full loss at each position, including both positive and negative terms. Defaults to unit weights. |
| `pos_weight` | jt.Var or None | `None` | Scales only the positive term. Defaults to unit weights. For a label with 30 positive and 90 negative examples, a starting value is 3. |
| `size_average` | bool | `True` | Selects the reduction when `reduction=None`. Use `True` for the mean or `False` for the sum. |
| `reduction` | str or None | `None` | Explicit `'none'`, `'sum'` or `'mean'` takes priority over `size_average`. These keep the terms, sum them or average over all elements, respectively. |

## Calling the module and return value

`criterion(output, target)` returns a `jt.Var`. Pass floating-point scores as `output` and floating-point labels in `[0, 1]` of exactly the same shape as `target`. Predictions of shape `(N, 1)` require labels with the same second dimension. Mismatched shapes raise `ValueError`. The `'none'` mode preserves the input shape. Sum and mean each return one value.

Let `z` be a score, `t` its target, `w` the overall weight and `q` the positive weight. Each loss equals `w * ((1 - t) * softplus(z) + q * t * softplus(-z))`. The positive weight has no effect where `t=0` and scales just the positive part of a soft label. The mean divides by the element count.

## Broadcasting and extreme scores

Both weights should broadcast to the input shape. For `(N, C)`, use `(C,)` for class weights. For `(N, C, H, W)`, use `(C, 1, 1)`. A one-dimensional weight aligns from the right and can accidentally weight the width axis.

Computing `softplus(-z)` as `max(-z, 0) + log1p(exp(-abs(z)))` avoids exponential overflow. Even at `z=-100`, an unweighted positive example incurs a loss close to 100. Supply finite scores. To mask positions, give finite scores zero weight and handle the averaging denominator separately.

## Example

Use positive weights of 3 and 2 for the two classes and an overall weight of 0.5 for the second sample. At zero logits, every unweighted term equals `log(2)`.

```python
import math
import numpy as np
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
z = jt.zeros((2, 2))
t = jt.array([[1., 0.], [0., 1.]])
w = jt.array([[1.], [0.5]])
q = jt.array([3., 2.])
terms = nn.BCEWithLogitsLoss(weight=w, pos_weight=q, reduction="none")(z, t)
expected = math.log(2) * np.array([[3., 1.], [0.5, 1.]])
np.testing.assert_allclose(terms.numpy(), expected, atol=1e-6)
loss = nn.BCEWithLogitsLoss(weight=w, pos_weight=q)(z, t).sync()
assert loss.location() == "cpu"
assert abs(loss.item() - expected.mean()) < 1e-6
extreme = nn.BCEWithLogitsLoss()(jt.array([-100., 100.]), jt.array([1., 0.]))
assert abs(extreme.item() - 100.) < 1e-5
```
