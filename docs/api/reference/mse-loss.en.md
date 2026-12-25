# jittor.nn.MSELoss

`class jittor.nn.MSELoss(reduction='mean')`

<!-- implementation -->

Measure regression error by squaring the difference between each prediction and its target. Use this for continuous quantities such as coordinates or pixel intensities. Doubling an error quadruples its loss, giving large errors more influence during training.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `reduction` | str | `'mean'` | `'none'` returns elementwise squared errors, `'sum'` adds all elements and `'mean'` averages all elements. Other values raise `ValueError` when evaluating the loss. |

## Inputs and output

`criterion(output, target) → jt.Var`. Supply predictions and targets as floating tensors of the same shape. Let `d = output - target` have `M` elements. For shape `(N, D)`, `M = N * D`.

| `reduction` | Result | Gradient with respect to predictions |
|---|---|---|
| `'none'` | Elementwise squares `d * d` with the input shape | Each entry has derivative `2 * d` with respect to its matching prediction |
| `'sum'` | A single-value tensor containing the sum of squares | `2 * d` |
| `'mean'` | A single-value tensor containing the sum of squares divided by `M` | `2 * d / M` |

The default mean includes feature and spatial axes. For two coordinates per sample, summing their squared errors before averaging over the batch gives twice the default loss. Express that objective as `nn.MSELoss(reduction='none')(output, target).sum(dim=1).mean()`.

## Example

Two samples have two predictions each. The four errors are `1, -2, 0, 3`. Their squares sum to 14 and average to 3.5. With mean reduction, each gradient equals the error times `2/4`.

```python
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
output = jt.array([[2., 1.], [4., 5.]])
target = jt.array([[1., 3.], [4., 2.]])
terms = nn.MSELoss(reduction="none")(output, target)
loss = nn.MSELoss()(output, target).sync()
assert loss.location() == "cpu"
assert list(terms.shape) == [2, 2]
assert terms.tolist() == [[1., 4.], [0., 9.]]
assert nn.MSELoss(reduction="sum")(output, target).item() == 14.
assert loss.item() == 3.5
dx = jt.grad(loss, output)
assert dx.tolist() == [[0.5, -1.], [0., 1.5]]
print(loss.item(), dx.tolist())
```

Expected output

```text
3.5 [[0.5, -1.0], [0.0, 1.5]]
```

## Common errors

- With one prediction per sample, subtracting targets shaped `(N,)` from predictions shaped `(N, 1)` can broadcast to `(N, N)` and compare every prediction with every target. Align the targets with `target.reshape((-1, 1))` and check both shapes.
- Padding in variable-length sequences counts toward the default denominator. To exclude it, use `'none'`, mask and sum the valid terms, then divide by the number of valid elements. Count every feature covered by the mask and check that the count is positive.
- Use the loss tensor to compute [gradients](grad.en.md). Reserve the Python number from `.item()` for logging or display.
