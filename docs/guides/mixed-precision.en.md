# Mixed precision training

[Contents](index.en.md) · [中文](mixed-precision.md)

Start with a small FP32 batch and record the loss and parameter update. Mixed precision uses smaller types for operations such as matrix multiplication while keeping parameters and sensitive reductions in FP32. Memory savings depend on the share of intermediate tensors. Speed depends on hardware, matrix sizes and conversion overhead.

| Type | When to use it | Gradient scaling |
| --- | --- | --- |
| FP32 | Reference results and numerical debugging | No |
| FP16 | GPUs with half precision matrix math. Tiny gradients may underflow | Usually enabled |
| BF16 | Where supported, similar exponent range to FP32 with fewer significant bits | Usually disabled |

## Native Jittor with FP32 weights

Train a CUDA linear layer toward zero. Scope the precision change to the forward pass and compute the loss in FP32 outside the scope. The initial scale here is for this small example.

```python
import jittor as jt

jt.flags.use_cuda = 1
jt.set_global_seed(0)
model = jt.nn.Linear(8, 4)
x = jt.ones((16, 8))
opt = jt.optim.SGD(model.parameters(), lr=0.01)
scaler = jt.amp.GradScaler(init_scale=128.0)
losses = []
for step in range(3):
    with jt.flag_scope(auto_mixed_precision_level=5):
        out = model(x)
    loss = (out.float32() ** 2).mean()
    opt.backward(scaler.scale(loss))
    scaler.step(opt)
    scaler.update()
    losses.append(loss.item())
assert str(out.sync().device).startswith("cuda")
assert str(out.dtype) == "float16" and str(model.weight.dtype) == "float32"
assert losses[-1] < losses[0]
print(losses, scaler.get_scale())
```

`scale` magnifies the loss to keep small gradients representable. `step` unscales the gradients and skips updates with infinities or NaNs. `update` adjusts the scale for the next step. For gradient clipping, call `scaler.unscale_(opt)` once after backward, then clip before `step`.

## Torch frontend

Run in a fresh process with the [compatibility package](../compatibility/torch-shim.en.md). `autocast` selects operator precision. Run backward outside the context.

```python
from jittor.compat.shim import activate
activate()
import torch

model = torch.nn.Linear(8, 4).cuda()
x = torch.ones((16, 8), device="cuda")
opt = torch.optim.SGD(model.parameters(), lr=0.01)
scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
opt.zero_grad()
with torch.autocast("cuda", dtype=torch.float16):
    out = model(x)
loss = out.float().square().mean()
scaler.scale(loss).backward()
scaler.step(opt)
scaler.update()
assert out.is_cuda and out.dtype == torch.float16
print(loss.item(), scaler.get_scale())
```

## If the loss stalls

Repeat the same batch in FP32. If that works, check whether forward values already overflowed. The largest finite FP16 value is 65504. A large sum of squares can overflow before conversion, so cast inputs to FP32 before sensitive operations. If the forward pass is finite but the scale keeps decreasing, check gradients and learning rate and try a smaller initial scale. Save `scaler.state_dict()` with the training state and restore it with `load_state_dict()`.
