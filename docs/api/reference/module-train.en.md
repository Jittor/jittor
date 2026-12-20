# jittor.Module.train

`jittor.Module.train()`

<!-- implementation -->

Put this module and its registered descendants into training mode. Call `model.train()` when training starts or validation ends so that layers such as Dropout and BatchNorm use training behavior on subsequent inputs.

## Parameters

No arguments.

## Return value and scope

Changes the mode in place and returns `self`. Inspect it with `model.training` or `model.is_training()`. The native method takes no boolean argument. Use [eval](module-eval.en.md) for evaluation mode.

- Calling `train()` on a parent overrides an earlier evaluation setting on its descendants. To keep a particular child in evaluation mode, call `model.train()` followed by `model.encoder.eval()`.
- The base class defaults to training mode, but subclasses can choose a different initial mode. Native [Dropout](dropout.en.md) defaults to `is_train=False`, so explicitly switch the whole model before training.
- Training mode controls the forward behavior. Frozen parameters stay frozen. Calling `train()` leaves an active [no_grad](no-grad.en.md) context in place and performs no optimizer update. Use `model.requires_grad_(True)` to re-enable parameter gradients.

## Example

A child with dropout probability 1 gives deterministic outputs in both modes. Check that switching to training leaves a previously frozen weight frozen.

```python
import jittor as jt

jt.flags.use_cuda = 0

class Block(jt.Module):
    def __init__(self):
        super().__init__()
        self.weight = jt.array([2.])
        self.drop = jt.nn.Dropout(p=1.)

    def execute(self, x):
        return self.drop(x * self.weight)

model = Block().requires_grad_(False)
x = jt.array([1., 3.])
model.eval()
assert model(x).tolist() == [2., 6.]
assert model.train() is model
assert model.training and model.drop.training
assert not model.weight.requires_grad
out = model(x).sync()
assert out.location() == "cpu" and out.tolist() == [0., 0.]
```
