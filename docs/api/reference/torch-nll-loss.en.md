# torch.nn.NLLLoss

`class torch.nn.NLLLoss(*args, **kwargs)`

<!-- implementation -->

Select the target class log probability at each position, negate it and apply a class weight. This module often follows `torch.nn.functional.log_softmax`. For raw scores, use [`CrossEntropyLoss`](torch-cross-entropy-loss.en.md) directly.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Mapped to `weight`, `size_average` and `ignore_index` in order. Extra positions are ignored. Only pass the weight positionally because the second option fails at evaluation. |
| `**kwargs` | Keyword arguments | None supplied | Saved and passed to native [`jittor.nn.nll_loss`](nll-loss.en.md) when the module runs. Positional arguments override matching keywords. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `weight` | Tensor or None | `None` | Floating-point class weights of shape `(C,)` on the input device. Defaults to unit weights. |
| `ignore_index` | int | `-100` | Skip this class index, often used for padding. Pass by keyword. |
| `reduction` | str | `'mean'` | Pass by keyword. Use `'none'` for per-position losses, `'sum'` for their sum or `'mean'` for a weighted mean. |

The compatibility constructor defers option checking. The underlying function rejects `size_average` and `reduce`. Even explicitly passing `None` for either raises `TypeError` when the module runs. Use `reduction` to choose the aggregation.

## Calling the module and return values

Construction returns a loss module. Calling `criterion(log_probs, target)` returns a tensor. Input shapes include `(C,)`, `(N, C)` and `(N, C, ...)`. Removing the class axis gives the shape of both `target` and the unreduced loss. Use integer labels, preferably `torch.int64`, in `[0, C)` except for the ignore index. The module performs no logarithm or normalization on the input.

A position labeled `t` contributes `-weight[t] * log_probs[t]`. Ignored positions contribute zero. The sum and mean each return a single value in a tensor. The mean divides by the total selected weight at valid positions, which defaults to the valid position count. Skip the mean when every position is ignored or the denominator is zero.

## Example with a padding label

The two valid targets have probabilities `1/2` and `1/4` and weights 1 and 2. Take natural logarithms of the probabilities first. The mean should be `(log(2) + 2 * log(4)) / 3`.

```python
from jittor.compat.shim import activate
activate()
import torch
import math

prob = torch.tensor([[0.5, 0.5], [0.75, 0.25], [0.5, 0.5]], device="cpu")
logp = torch.log(prob)
target = torch.tensor([0, 1, -1], dtype=torch.int64, device="cpu")
weight = torch.tensor([1., 2.], device="cpu")
terms = torch.nn.NLLLoss(weight=weight, ignore_index=-1, reduction="none")(logp, target)
assert terms.sync().location() == "cpu" and tuple(terms.shape) == (3,)
assert terms.tolist()[-1] == 0.
loss = torch.nn.NLLLoss(weight=weight, ignore_index=-1)(logp, target)
assert abs(loss.item() - (math.log(2) + 2 * math.log(4)) / 3) < 1e-5
print(round(loss.item(), 4))
```

```text
1.1552
```
