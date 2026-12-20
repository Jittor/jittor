# torch.nn.BCEWithLogitsLoss

`class torch.nn.BCEWithLogitsLoss(weight=None, pos_weight=None, size_average=True, reduction=None)`

<!-- implementation -->

Compute binary cross entropy independently for each label in binary or multilabel classification. Pass raw model scores (logits). The loss combines sigmoid with binary cross entropy. For mutually exclusive classes at a position, see [`CrossEntropyLoss`](torch-cross-entropy-loss.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `weight` | Tensor or None | `None` | Multiplies the entire elementwise loss. Use a shape that broadcasts to the input, such as `(N, 1)` for per-sample weights on `(N, C)` inputs. |
| `pos_weight` | Tensor or None | `None` | Scales only the positive term. Defaults to one. For class weights use `(C,)` on `(N, C)` inputs or `(C, 1, 1)` on `(N, C, H, W)` inputs. |
| `size_average` | bool | `True` | When `reduction=None`, `True` takes the mean and `False` takes the sum. |
| `reduction` | str or None | `None` | Explicit `'none'`, `'sum'` or `'mean'` overrides `size_average`. |

## Calling the module and return values

Construction returns a loss module. Calling `criterion(logits, target)` takes floating-point tensors of identical shape and returns a tensor. Targets should lie in `[0, 1]` and may be soft labels. Shape mismatches such as `(N,)` paired with `(N, 1)` raise `ValueError`. Match weights to the input dtype and device.

For `p = sigmoid(x)`, target `y`, element weight `w` and positive weight `a`, the loss is mathematically equivalent to `-w * (a * y * log(p) + (1-y) * log(1-p))`. Omitted weights count as one. Supply finite logits directly to benefit from the stable implementation.

- `'none'` preserves the input shape, `'sum'` adds all elements, and `'mean'` divides the sum by the element count. Zero-weight elements still count in the denominator.
- The compatibility class follows the argument order of native [`jittor.nn.BCEWithLogitsLoss`](bce-with-logits.en.md). The second argument is `pos_weight` and there is no `reduce` argument. Specify weights and reduction by keyword.

## Example separating positive and element weights

All three logits are zero, giving an unweighted loss of `log(2)` each. The first two elements both have weight 2. Only the first gets an additional positive factor of 3. The third loss is zero and the mean still divides by 3.

```python
from jittor.compat.shim import activate
activate()
import torch
import math

scores = torch.tensor([0., 0., 0.], device="cpu")
labels = torch.tensor([1., 0., 1.], device="cpu")
w = torch.tensor([2., 2., 0.], device="cpu")
a = torch.tensor([3., 3., 3.], device="cpu")
terms = torch.nn.BCEWithLogitsLoss(weight=w, pos_weight=a, reduction="none")(scores, labels)
assert terms.sync().location() == "cpu" and tuple(terms.shape) == (3,)
for value, factor in zip(terms.tolist(), [6, 2, 0]):
    assert abs(value - factor * math.log(2)) < 1e-5
loss = torch.nn.BCEWithLogitsLoss(weight=w, pos_weight=a)(scores, labels)
assert abs(loss.item() - 8 * math.log(2) / 3) < 1e-5
print(round(loss.item(), 4))
```

```text
1.8484
```
