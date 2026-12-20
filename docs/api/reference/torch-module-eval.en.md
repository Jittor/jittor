# torch.nn.Module.eval

`torch.nn.Module.eval()`

<!-- implementation -->

Switch the module and its descendants to evaluation mode before validation, inference or output comparisons. Mode-dependent layers adjust their behavior. For example, [`Dropout`](torch-dropout.en.md) passes its input through unchanged.

## Parameters

Takes no arguments. To choose the mode with a boolean, use [`train(mode)`](torch-module-train.en.md).

## Returns and gradients

Returns the module itself. The compatibility layer uses the same mode switch as `train(False)`, setting `training` to `False` and propagating it to child modules. This setting persists until the next mode change. Leaving a block of code does not restore the previous mode.

Evaluation preserves parameter `requires_grad` settings and still allows differentiation with respect to inputs. For prediction alone, use [`torch.no_grad()`](torch-no-grad.en.md) as well to disable gradient recording. Resume training with `model.train()`.

## Example differentiating the input during evaluation

With Dropout disabled the values pass through unchanged. Backpropagating the sum of the outputs gives each input element a gradient of one.

```python
from jittor.compat.shim import activate
activate()
import torch

drop = torch.nn.Dropout(p=0.5)
assert drop.eval() is drop and not drop.training
x = torch.tensor([2., -1., 4.], device="cpu", requires_grad=True)
y = drop(x)
assert y.sync().location() == "cpu"
assert y.detach().tolist() == [2., -1., 4.]
y.sum().backward()
assert x.grad.tolist() == [1., 1., 1.]
print(drop.training, x.grad.tolist())
```

```text
False [1.0, 1.0, 1.0]
```
