# jittor.nn.cross_entropy_loss

`jittor.nn.cross_entropy_loss(output, target, weight=None, ignore_index=None, reduction='mean')`

<!-- implementation -->

Compute cross entropy directly from floating-point scores and integer class indices for tasks with one class per sample, token or pixel. Native `nn.cross_entropy` is an alias of this function. The default differs from the [CrossEntropyLoss](cross-entropy-loss.en.md) class. The function checks every index by default, so pass `ignore_index=-100` explicitly for data padded with `-100`.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `output` | jt.Var | Required | Raw floating-point scores of shape `(N, C, ...)`, with batch size `N` and class count `C`. |
| `target` | jt.Var | Required | `int32` or `int64` class indices of shape `(N, ...)`. Supply one integer per position, either in `[0, C)` or equal to the ignored value. |
| `weight` | jt.Var or None | `None` | Floating-point class weights of shape `(C,)` selected by the target class. Defaults to unit weights. |
| `ignore_index` | int or None | `None` | Set an integer to zero out loss and gradients at matching target positions and exclude them from the averaging denominator. |
| `reduction` | str | `'mean'` | `'none'` keeps weighted losses by position, `'sum'` adds them and `'mean'` divides by the total weight of valid positions. |

## Return value and calculation

Returns a `jt.Var`. The `'none'` result has the target shape. Other modes return one value. For a row of scores `z` and target class `t`, first shift by `s = z - max(z)`, then compute `log(sum(exp(s))) - s[t]` and multiply by the class weight. Shifting avoids overflow from exponentiating large finite scores directly. With log probabilities already available, use [nll_loss](nll-loss.en.md).

## Sequence inputs and padding

- For model outputs of shape `(N, T, C)`, apply `output.transpose(0, 2, 1)` to obtain `(N, C, T)` for targets of shape `(N, T)`. A direct `reshape` can mix time steps and classes.
- `ignore_index` skips only positions whose targets match the specified value. If the index is also a valid class, that class still participates in normalization elsewhere. Out-of-range indices that are not ignored may raise `IndexError` at synchronization.
- The default mean weights valid positions across the whole batch. Skip batches with all positions ignored or all selected weights zero because averaging would compute `0/0`.

## Example

One sequence has three tokens, with padding in the last position. Both scores at the first step are 1000, giving the correct class probability 0.5. At the second step the correct class has probability 0.75. Compare the individual losses, the weighted mean and the class interface's default handling of padding.

```python
import math
import numpy as np
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
scores = jt.array([[[1000., 1000.], [0., math.log(3.)], [1., 2.]]])
logits = scores.transpose(0, 2, 1)
target = jt.array([[0, 1, -100]], dtype="int32")
weight = jt.array([1., 2.])
terms = nn.cross_entropy_loss(logits, target, weight=weight,
                              ignore_index=-100, reduction="none")
loss = nn.cross_entropy_loss(logits, target, weight=weight, ignore_index=-100).sync()
assert loss.location() == "cpu"
assert list(terms.shape) == [1, 3]
expected = [math.log(2), 2 * math.log(4 / 3), 0.]
np.testing.assert_allclose(terms.numpy(), [expected], atol=1e-6)
assert abs(loss.item() - sum(expected) / 3) < 1e-6
assert abs(nn.CrossEntropyLoss(weight=weight)(logits, target).item() - loss.item()) < 1e-6
```
