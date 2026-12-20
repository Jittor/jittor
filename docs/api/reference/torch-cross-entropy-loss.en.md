# torch.nn.CrossEntropyLoss

`class torch.nn.CrossEntropyLoss(weight=None, size_average=None, ignore_index=-100, reduce=None, reduction='mean', label_smoothing=0.0)`

<!-- implementation -->

Measure how well class scores match a target distribution when each position belongs to one of `C` mutually exclusive classes. Supply raw scores (logits). The module computes log probabilities internally. For existing log probabilities and integer labels, see [`NLLLoss`](torch-nll-loss.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `weight` | Tensor or None | `None` | Floating-point class weights of shape `(C,)`. Match the input dtype and device. Defaults to equal weights. The module registers this tensor as a buffer. |
| `size_average` | bool or None | `None` | Legacy option. When reducing, `False` selects a sum and `True` selects a mean. |
| `ignore_index` | int | `-100` | Skip integer labels equal to this value, often padding positions. A nonnegative ignore index is invalid for probability targets. |
| `reduce` | bool or None | `None` | Legacy option. `False` keeps per-position losses. If either legacy option is set, the pair overrides `reduction` and an omitted option counts as `True`. |
| `reduction` | str | `'mean'` | `'none'` keeps each position, `'sum'` adds them, and `'mean'` chooses a denominator based on the target type. |
| `label_smoothing` | float | `0.0` | Use a value `s` in `[0, 1]` to replace the target distribution `q` with `(1-s)*q + s/C`. Integer labels represent one-hot distributions. |

## Calling the module and return values

Construction returns a loss module. Calling `criterion(input, target)` returns a tensor. Input shapes include `(C,)`, `(N, C)` and `(N, C, ...)`. The class axis is axis 1 for batched inputs. For sequence scores stored as `(N, T, C)`, first apply `transpose(1, 2)`.

| Target | Shape and values | Mean denominator |
|---|---|---|
| Integer class | Remove the class axis and use `torch.int64`. Except for the ignore index, labels must be in `[0, C)`. | Sum of target class weights at valid positions, or the number of valid positions for equal unit weights. Smoothing leaves this denominator unchanged. |
| Floating-point probabilities | Same shape as the input. Supply nonnegative entries summing to one at each position. | Number of positions, even when using class weights. |

Each position contributes `-sum_c(weight[c] * q[c] * log_softmax(input)[c])`. Ignored positions contribute zero. With `'none'` the result drops the class axis. Both `'sum'` and `'mean'` return a single value in a tensor. A batch with all labels ignored or zero total effective weight can produce a `NaN` mean. The compatibility layer extends native [`jittor.nn.CrossEntropyLoss`](cross-entropy-loss.en.md) with probability targets and label smoothing.

## Example comparing two representations of the same labels

Each class has probability one half at both positions. With weights 1 and 3, integer targets give a denominator of 4 and one-hot floating-point targets give 2. The integer example also includes a padding position.

```python
from jittor.compat.shim import activate
activate()
import torch
import math

scores = torch.tensor([[0., 0.], [0., 0.], [1., 2.]], device="cpu")
labels = torch.tensor([0, 1, -100], dtype=torch.int64, device="cpu")
probs = torch.tensor([[1., 0.], [0., 1.]], device="cpu")
weights = torch.tensor([1., 3.], device="cpu")
terms = torch.nn.CrossEntropyLoss(weight=weights, reduction="none")(scores, labels)
assert terms.sync().location() == "cpu" and tuple(terms.shape) == (3,)
assert terms.tolist()[-1] == 0.
criterion = torch.nn.CrossEntropyLoss(weight=weights)
hard = criterion(scores, labels).item()
soft = criterion(scores[:2], probs).item()
assert abs(hard - math.log(2)) < 1e-5
assert abs(soft - 2 * math.log(2)) < 1e-5
print(round(hard, 4), round(soft, 4))
```

```text
0.6931 1.3863
```
