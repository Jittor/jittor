# torch.nn.L1Loss

`class torch.nn.L1Loss(size_average=None, reduce=None, reduction='mean')`

<!-- implementation -->

Measure absolute differences between predictions and targets. The default returns mean absolute error. Each additional unit of deviation adds one unit to the elementwise loss. The result has the same physical units as the regression target.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `size_average` | bool or None | `None` | Legacy option. When reducing, `False` takes the sum and `True` takes the mean. |
| `reduce` | bool or None | `None` | Legacy option. `False` keeps individual losses regardless of `size_average`. Setting either legacy option overrides `reduction` and treats the omitted option as `True`. |
| `reduction` | str | `'mean'` | `'none'` keeps absolute errors, `'sum'` adds all errors, and `'mean'` divides the sum by the element count. |

## Calling the module and return values

The compatibility layer uses native [`jittor.nn.L1Loss`](l1.en.md). Construction returns a loss module. Calling `criterion(prediction, target)` returns a tensor. Use floating-point inputs of the same shape on the same device. For predictions of shape `(N, 1)`, reshape targets to `(N, 1)` too. A target of shape `(N,)` can broadcast the difference to `(N, N)`.

- Let `d = prediction - target`. The unreduced loss is `abs(d)` with the input shape. At nonzero errors the derivative of each term with respect to the prediction is `sign(d)`.
- A sum or mean returns a single value in a tensor. With input shape `(N, D)`, the mean divides by `N * D`. For a mean per sample, use `reduction='none'` and call `mean(dim=1)` on the result.
- To keep individual errors, write `L1Loss(reduction='none')`. A string in the first position binds to `size_average`. For gradients that approach zero smoothly near the target, see [`SmoothL1Loss`](torch-smooth-l1-loss.en.md).

## Example averaging absolute errors per sample

Two records each contain two observations. Their mean absolute errors are 1 and 3. The average over all four elements is 2.

```python
from jittor.compat.shim import activate
activate()
import torch

pred = torch.tensor([[1., 2.], [6., 1.]], device="cpu")
target = torch.tensor([[1., 4.], [2., 3.]], device="cpu")
terms = torch.nn.L1Loss(reduction="none")(pred, target)
assert terms.sync().location() == "cpu" and tuple(terms.shape) == (2, 2)
assert terms.tolist() == [[0., 2.], [4., 2.]]
per_sample = terms.mean(dim=1)
assert per_sample.tolist() == [1., 3.]
assert torch.nn.L1Loss()(pred, target).item() == 2.
assert torch.nn.L1Loss(reduction="sum")(pred, target).item() == 8.
print(per_sample.tolist())
```

```text
[1.0, 3.0]
```
