# Port a Python training script

[Contents](index.en.md) · [中文](torch.md)

Start in a [dedicated environment](torch-shim.en.md) with a small fixed input. This uses separate steps for clearing gradients, backward and the parameter update. With the environment entry point installed, omit the first two lines.

```python
from jittor.compat.shim import activate
activate()
import torch

torch.manual_seed(0)
model = torch.nn.Linear(1, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
x = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
y = 2 * x + 1
for step in range(100):
    optimizer.zero_grad()
    loss = ((model(x) - y) ** 2).mean()
    loss.backward()
    optimizer.step()
with torch.no_grad():
    value = model(torch.tensor([[4.0]])).item()
print(value)
assert abs(value - 9.0) < 0.1
```

## Check the port

1. Load identical weights and inputs in both environments. Equal seeds can produce different weights across frameworks.
2. Compare outputs with `eval()` and `no_grad()` first. Switch to `train()` to compare loss, parameter `.grad` values and updated weights.
3. Move both model and inputs to CUDA before creating the optimizer. Recheck errors after introducing [mixed precision](../guides/mixed-precision.en.md).

## Graph replay and profiling

`torch.compile(model)` returns the original model by default. Graph replay requires `reduce-overhead`, `max-autotune` or the `triton.cudagraphs` option. Custom compiler backends and `fullgraph=True` are unsupported.

For fixed-shape CUDA inference try `torch.compile(model, mode="reduce-overhead")` with `no_grad()`. For training wrap forward, backward and updates in a single step function. Jittor captures and replays device graphs. Data-dependent Python branches, scalar reads or shape changes can prevent capture. Check ordinary execution first, then measure warm latency.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.ones(32)
with torch.profiler.profile(record_shapes=True) as p:
    with torch.profiler.record_function("sum_squares"):
        result = (x * x).sum().item()
assert result == 32
print(p.key_averages().table(row_limit=5))
```

`record_function` labels a region and `key_averages()` groups its events. CUDA timing requires CUPTI. See [profiling](../performance/profiling.en.md) and the [Torch API index](../api/torch.en.md).
