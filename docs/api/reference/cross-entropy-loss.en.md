# jittor.nn.CrossEntropyLoss

`class jittor.nn.CrossEntropyLoss(weight=None, ignore_index=-100, reduction='mean')`

<!-- implementation -->

For classification with one correct class per position, measure the error using the probability assigned to that class. Pass raw scores (logits) directly from the final layer. Applying softmax first makes the loss normalize the probabilities again as scores.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `weight` | jt.Var or None | `None` | Floating class weights of shape `(C,)`. A position with label `c` uses `weight[c]`. All classes default to weight one. |
| `ignore_index` | int or None | `-100` | Positions with this target contribute neither loss nor weight to the mean. `None` disables ignoring. The native function `nn.cross_entropy_loss` defaults to `None` for this argument. |
| `reduction` | str | `'mean'` | `'none'` keeps weighted losses per position, `'sum'` adds them and `'mean'` divides that sum by the total weight of valid positions. |

## Inputs and output

`criterion(output, target) → jt.Var`. Supply floating scores with classes on axis 1, counting from zero. Use `int32` or `int64` class IDs in `target`. Every ID except the ignored value must be in `[0, C)`.

| Task | `output` | Shape of `target` and the `'none'` result |
|---|---|---|
| Per example | `(N, C)` | `(N,)` |
| Per token | `(N, C, T)` | `(N, T)` |
| Per pixel | `(N, C, H, W)` | `(N, H, W)` |

`'sum'` and `'mean'` return a tensor with one value. Pass it directly to the optimizer during training. Use `.item()` to read it for logging.

## Computation and gradients

For a row of logits `z` and target `t`, let `m = max(z)`. Subtracting the maximum before exponentiation avoids overflow for large logits. The row loss is `w * (log(sum(exp(z - m))) - (z[t] - m))`, with `w` the weight of the target class. Ignored positions produce zero loss and zero logit gradients.

With sum reduction, the logit gradient for class `c` on a valid row is `w * (softmax(z)[c] - 1[c == t])`. The indicator is one when the condition holds and zero otherwise. Mean reduction also divides this gradient by the total valid weight. If all rows are ignored or all selected weights are zero, the mean evaluates to `0/0`. Skip such batches in the training loop.

## Example

The first two targets have probabilities `1/2` and `1/4` with weights one and three. The third position is ignored. The mean loss is `(log(2) + 3 * log(4)) / 4`.

```python
import math
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
logits = jt.array([[0., 0.], [math.log(3.), 0.], [0., 0.]])
target = jt.array([0, 1, -100], dtype="int32")
weights = jt.array([1., 3.])
rows = nn.CrossEntropyLoss(weight=weights, reduction="none")(logits, target)
loss = nn.CrossEntropyLoss(weight=weights)(logits, target).sync()
assert loss.location() == "cpu"
assert list(rows.shape) == [3]
a, b, ignored = rows.tolist()
assert abs(a - math.log(2.)) < 1e-6
assert abs(b - 3. * math.log(4.)) < 1e-6
assert ignored == 0.
assert abs(loss.item() - (a + b) / 4.) < 1e-6
print(round(loss.item(), 5))
```

Expected output

```text
1.21301
```

## Common errors

- A [linear layer](linear.en.md) often produces token logits shaped `(N, T, C)`. Use `output.transpose(0, 2, 1)` to move the class axis. Reshaping alone mixes scores from different tokens.
- The native interface expects one integer per position. Avoid one-hot matrices and target probability distributions. An out-of-bounds ID may raise an error only at synchronization. Check that the padding ID matches `ignore_index`.
