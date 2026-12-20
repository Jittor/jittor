# torch.nn.SmoothL1Loss

`class torch.nn.SmoothL1Loss(*args, **kwargs)`

<!-- implementation -->

Transition smoothly between quadratic and linear penalties in regression tasks such as coordinate prediction. The gradient shrinks near the target. Far from the target, each unreduced term has gradient magnitude at most one.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Only the first argument maps to `reduction`. Further arguments are ignored. Pass `beta` by keyword. |
| `**kwargs` | Keyword arguments | None supplied | Forwarded to `torch.nn.functional.smooth_l1_loss` during evaluation. A positional argument overrides a matching keyword. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `reduction` | str | `'mean'` | Use `'none'` for elementwise losses, `'sum'` for their sum or `'mean'` to average all elements. |
| `beta` | float | `1.0` | Threshold that sets the width of the quadratic region. Zero selects [`L1Loss`](torch-l1-loss.en.md). A negative value raises `RuntimeError` at evaluation. |
| `size_average` | bool or None | `None` | Legacy option. When reducing, `True` selects a mean and `False` a sum. |
| `reduce` | bool or None | `None` | Legacy option. `False` disables reduction. Setting either legacy option overrides `reduction` and treats the omitted option as `True`. |

## Calling the module and return values

Construction returns a loss module. Call `criterion(prediction, target)` with floating-point tensors of the same shape. Let `d = abs(prediction - target)`. For `beta > 0`, each term follows one of two rules.

- When `d < beta`, the loss is `0.5 * d**2 / beta`.
- When `d >= beta`, the loss is `d - 0.5 * beta`. The values and slopes agree at the boundary.

The unreduced tensor preserves the input shape. A sum or mean returns a single value in a tensor. The compatibility layer converts legacy options to a reduction before calling native [`jittor.nn.smooth_l1_loss`](smooth-l1-loss.en.md). Increasing `beta` reduces the loss and gradient magnitude for a fixed small error in the quadratic region.

## Example below, at and above the threshold

Set `beta=2` for absolute errors of 1, 2 and 4. Changing the threshold to zero recovers the absolute errors.

```python
from jittor.compat.shim import activate
activate()
import torch

pred = torch.tensor([-1., 2., 4.], device="cpu")
target = torch.tensor([0., 0., 0.], device="cpu")
terms = torch.nn.SmoothL1Loss(beta=2., reduction="none")(pred, target)
assert terms.sync().location() == "cpu" and tuple(terms.shape) == (3,)
assert terms.tolist() == [0.25, 1., 3.]
assert torch.nn.SmoothL1Loss(beta=2., reduction="sum")(pred, target).item() == 4.25
absolute = torch.nn.SmoothL1Loss(beta=0., reduction="none")(pred, target)
assert absolute.tolist() == [1., 2., 4.]
print(terms.tolist(), absolute.tolist())
```

```text
[0.25, 1.0, 3.0] [1.0, 2.0, 4.0]
```
