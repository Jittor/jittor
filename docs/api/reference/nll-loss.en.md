# jittor.nn.nll_loss

`jittor.nn.nll_loss(output, target, weight=None, ignore_index=-100, reduction='mean')`

<!-- implementation -->

Compute negative log likelihood by selecting the log probability of the target class at each position and negating it. Use this function when the model already produces `nn.log_softmax` values. For raw scores use [cross_entropy_loss](cross-entropy-function.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `output` | jt.Var | Required | Floating-point natural log probabilities. Use `(C,)` for one sample or `(N, C, ...)` for batched input with classes on axis 1. |
| `target` | jt.Var | Required | `int32` or `int64` class indices. Remove the class axis from `output` to obtain the target shape. Apart from the ignored value, indices must be in `[0, C)`. |
| `weight` | jt.Var or None | `None` | Floating-point class weights of shape `(C,)`. Each target selects one weight. Defaults to unit weights. |
| `ignore_index` | int | `-100` | Skip positions with this target index. A padding value outside the class range is allowed. |
| `reduction` | str | `'mean'` | `'none'` preserves individual losses, `'sum'` adds them and `'mean'` divides their sum by the total weight of valid targets. |

## Return value and shapes

Returns a `jt.Var`. Both sum and mean return a single value. The `'none'` result has the target shape with zeros at ignored positions.

| Task | `output` | `target` and `'none'` result |
|---|---|---|
| Single sample | `(C,)` | Scalar `()` |
| Batched classification | `(N, C)` | `(N,)` |
| Segmentation | `(N, C, H, W)` | `(N, H, W)` |

For a valid target `t`, the loss is `-weight[t] * output[t]`, showing just the class index. Each occurrence contributes its class weight to the denominator. Skip batches with all targets ignored or all selected weights zero because the mean would compute `0/0`.

## Checking the inputs

Before calling, check that every sample has exactly one target, weights form a vector and all non-ignored labels are in range. Some execution paths can silently give zero loss for out-of-range labels or broadcast incorrectly shaped weights. Check the inputs even when no exception is raised.

The function reads the selected score directly without normalization. Passing positive probabilities gives negative losses. A zero probability has a log of negative infinity and may produce an infinite loss if selected. Use `nn.log_softmax(logits, dim=1)` on raw batched scores to avoid underflow when taking the log of a separately computed probability.

## Example

The targets are class 0, class 1 and a padding index. The first two selected probabilities are 0.5 and 0.25 with weights 2 and 3, so the mean divides by 5.

```python
import math
import numpy as np
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
logp = jt.array([[0.5, 0.5], [0.75, 0.25], [0.5, 0.5]]).log()
target = jt.array([0, 1, -100], dtype="int32")
weight = jt.array([2., 3.])
rows = nn.nll_loss(logp, target, weight=weight, reduction="none")
loss = nn.nll_loss(logp, target, weight=weight).sync()
assert loss.location() == "cpu"
expected = [2 * math.log(2), 3 * math.log(4), 0.]
np.testing.assert_allclose(rows.numpy(), expected, atol=1e-6)
assert abs(loss.item() - sum(expected) / 5) < 1e-6
```
