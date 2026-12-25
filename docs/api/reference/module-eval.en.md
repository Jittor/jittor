# jittor.Module.eval

`jittor.Module.eval()`

<!-- implementation -->

Switch this module and all registered descendants to evaluation mode. Use it for validation, prediction or computing gradients with respect to inputs and weights while random dropout is disabled.

## Parameters

No arguments.

## Return value and mode

Returns the module itself and sets `training` to `False`. The setting persists until changed. Calling `eval()` on a child affects only that subtree. Restore training behavior throughout the model with [train](module-train.en.md).

In evaluation mode `Dropout` returns its input directly. BatchNorm layers configured to track running statistics use their saved statistics. Custom layers can check `self.training` in `execute` to choose between the two behaviors.

## Gradients during evaluation

| Goal | Usage |
|---|---|
| Disable training-time dropout and still differentiate a loss | Call `model.eval()` and compute as usual. This method does not call `stop_grad()` on parameters. |
| Predict without recording gradients for the forward pass | Call `model.eval()` and run the forward pass inside [jt.no_grad()](no-grad.en.md). |
| Freeze model parameters while differentiating inputs | Call `model.requires_grad_(False)` and keep differentiable inputs enabled for gradients. |

Leaving `jt.no_grad()` preserves the previously selected mode. Calling `model.eval()` also leaves previously disabled gradients disabled.

## Example

Disable dropout in evaluation mode and differentiate a weighted sum with respect to the weights. Then predict on the same input without tracking gradients.

```python
import jittor as jt

jt.flags.use_cuda = 0

class Scale(jt.Module):
    def __init__(self):
        super().__init__()
        self.weight = jt.array([2., 3.])
        self.drop = jt.nn.Dropout(p=0.5, is_train=True)

    def execute(self, x):
        return self.drop(x) * self.weight

model = Scale()
assert model.eval() is model
assert not model.training and not model.drop.training
assert not model.weight.is_stop_grad()
x = jt.array([4., 5.])
out = model(x)
dw = jt.grad(out.sum(), model.weight).sync()
assert dw.location() == "cpu" and dw.tolist() == [4., 5.]
with jt.no_grad():
    assert model(x).tolist() == [8., 15.]
assert not model.training
```
