# torch.nn.Dropout

`class torch.nn.Dropout(p=0.5, inplace=False, *a, **k)`

<!-- implementation -->

Randomly zero individual elements during training and scale the surviving values to preserve their expectation. Evaluation passes the values through unchanged. Typical uses include hidden features between linear layers and sequence representations.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `p` | float | `0.5` | Probability of zeroing each element, in `[0, 1]`. |
| `inplace` | bool | `False` | Write back to the input during training when p is positive. Leave disabled when the input is needed later or for backward. |
| `*a` | additional positional arguments | none | Forwarded to native initialization. Usually omitted to avoid confusion with mode and in-place options. |
| `**k` | additional keyword arguments | none | Forwarded to native initialization. The compatibility layer accepts `is_train` for initial mode. Normally switch with `train()` and `eval()`. |

## Inputs and output

`layer(x)` returns a tensor with the same shape and dtype, typically for floating-point features. During training with `0 < p < 1`, surviving elements are multiplied by `1/(1-p)`. Each call samples again. A small tensor need not have exactly the requested fraction of zeros. At `p=0` every element survives. At `p=1` all finite inputs become zero in training.

The Torch compatibility layer starts in training mode and takes `inplace` as the second positional argument. Native [Dropout](dropout.en.md) uses `is_train` in that position and starts with training disabled. Since `torch.no_grad()` only disables gradient recording, call `model.eval()` before inference as well.

## Example

Set the probability to 1 to compare training and evaluation deterministically. With in-place writes disabled, the original tensor retains its values.

```python
from jittor.compat.shim import activate
activate()
import torch

layer = torch.nn.Dropout(p=1.0)
x = torch.tensor([[1., -2.]], device="cpu")
assert layer.training
with torch.no_grad():
    training = layer(x)
assert training.sync().location() == "cpu"
assert training.tolist() == [[0., 0.]]
layer.eval()
evaluation = layer(x)
assert evaluation.tolist() == x.tolist() == [[1., -2.]]
print(training.tolist(), evaluation.tolist())
```
