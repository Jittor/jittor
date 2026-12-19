# Quickstart on CPU or CUDA

[Contents](index.en.md) · [中文](quickstart.md)

Train on four pairs, `(0, 1)`, `(1, 3)`, `(2, 5)` and `(3, 7)`, to learn `y = 2x + 1`. The model should predict about 9 for the unseen input `x = 4`. After [installation](installation.en.md), run either complete program below.

## CPU

```python
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
jt.set_global_seed(0)
x = jt.array([[0.0], [1.0], [2.0], [3.0]])
y = 2 * x + 1
model = nn.Linear(1, 1)
optimizer = jt.optim.SGD(model.parameters(), lr=0.05)

for step in range(100):
    loss = ((model(x) - y) ** 2).mean()
    optimizer.step(loss)

prediction = model(jt.array([[4.0]])).sync()
assert str(prediction.device) == "cpu"
value = prediction.item()
print(prediction.device, value)
assert abs(value - 9.0) < 0.1
```

## NVIDIA GPU (CUDA)

Enable CUDA before creating tensors and parameters. This version checks both placement and value. The first assertion fails if no GPU is available.

```python
import jittor as jt
from jittor import nn

assert jt.has_cuda and jt.get_device_count() > 0
jt.flags.use_cuda = 1
jt.set_global_seed(0)
x = jt.array([[0.0], [1.0], [2.0], [3.0]])
y = 2 * x + 1
model = nn.Linear(1, 1)
optimizer = jt.optim.SGD(model.parameters(), lr=0.05)

for step in range(100):
    loss = ((model(x) - y) ** 2).mean()
    optimizer.step(loss)

prediction = model(jt.array([[4.0]])).sync()
assert str(prediction.device).startswith("cuda")
value = prediction.item()
print(prediction.device, value)
assert abs(value - 9.0) < 0.1
```

## What happens in one step

1. `x` has shape `(4, 1)`, one row per example and one feature per row. `nn.Linear(1, 1)` predicts with one weight and one bias.
2. Subtract the target, square the differences and average them to obtain a scalar loss. Smaller values indicate a closer fit.
3. Native `optimizer.step(loss)` computes gradients and updates parameters. The Torch frontend separates these into `loss.backward()` and `optimizer.step()`.
4. `sync()` runs the work required for the prediction. `item()` reads one scalar. Use `numpy()` for a batch of predictions. Reads can wait for the device, so log the loss periodically.

Try `3 * x - 2` as the target and change the final expected value to 10. Continue with [autograd](../notes/index.en.md), [mixed precision](../guides/mixed-precision.en.md) or [multi-GPU training](../guides/distributed/distributed-training.en.md).
