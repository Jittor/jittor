# torch.nn.MSELoss

`class torch.nn.MSELoss(reduction='mean')`

<!-- implementation -->

Compute squared errors for continuous predictions. The default averages all elements to give the mean squared error. Doubling the absolute error quadruples that term. For a penalty that grows linearly at large errors, see [`L1Loss`](torch-l1-loss.en.md) or [`SmoothL1Loss`](torch-smooth-l1-loss.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `reduction` | str | `'mean'` | `'none'` returns elementwise squared errors, `'sum'` adds them, and `'mean'` takes the arithmetic mean over all elements. Other values raise `ValueError` during evaluation. |

## Calling the module and return values

Construction returns a loss module. Calling `criterion(prediction, target)` returns a tensor. Use floating-point tensors of the same shape on the same device. The compatibility layer follows the signature of native [`jittor.nn.MSELoss`](mse-loss.en.md). The constructor accepts only `reduction`. It has no `size_average`, `reduce` or `weight` option.

Let `d = prediction - target` and let `M` count all elements. For images of shape `(N, C, H, W)`, `M = N * C * H * W`. The default mean includes channels and pixels.

| Reduction | Result | Derivative with respect to the prediction |
|---|---|---|
| `'none'` | Tensor of the input shape with entries `d**2` | `2*d` for each term |
| `'sum'` | Single value `sum(d**2)` in a tensor | `2*d` |
| `'mean'` | Single value `sum(d**2)/M` in a tensor | `2*d/M` |

## Example averaging only valid elements

The fourth observation is missing. Keep individual errors, mask them and divide by the valid element count. Calling `.mean()` after zeroing the invalid term would still divide by four. This example uses a finite placeholder. Replace any missing `NaN` targets before computing the errors.

```python
from jittor.compat.shim import activate
activate()
import torch

pred = torch.tensor([2., 3., 4., 5.], device="cpu")
target = torch.tensor([1., 1., 3., 0.], device="cpu")
mask = torch.tensor([1., 1., 1., 0.], device="cpu")
terms = torch.nn.MSELoss(reduction="none")(pred, target)
assert terms.sync().location() == "cpu" and tuple(terms.shape) == (4,)
assert terms.tolist() == [1., 4., 1., 25.]
assert torch.nn.MSELoss()(pred, target).item() == 7.75
valid_mean = (terms * mask).sum() / mask.sum()
assert valid_mean.item() == 2.
print(valid_mean.item())
```

```text
2.0
```
