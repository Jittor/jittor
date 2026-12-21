# Where tensors run

[Contents](index.en.md) · [中文](device-placement.md)

The current settings determine where new tensors go. Lazy computations without an explicit placement may follow the execution context. Use an explicit copy and synchronization when placement matters. Use the result of a copy to move data. Start with CPU data and compute on the first visible NVIDIA GPU.

```python
import jittor as jt

with jt.flag_scope(use_cuda=0):
    x = jt.array([1.0, 2.0]).cpu().sync()
with jt.flag_scope(use_cuda=1):
    y = x.cuda(0)
    z = (y * 3).sync()
    assert str(x.device) == "cpu"
    assert str(z.device).startswith("cuda")
    result = z.cpu()
    assert result.tolist() == [3.0, 6.0]
    print(x.device, y.device, result.device)
```

Ordinal zero means the first GPU visible to this process. Launchers may restrict the device list. Inspect `x.device` and `y.device` instead of guessing physical IDs.

## When devices differ

1. Inspect model parameters, inputs, labels and temporary tensors, including constants created in a loop.
2. Create operands on the same device. Keep the return value of copies. A device mismatch may fail during graph construction.
3. Transfer data at batch boundaries and minimize host reads in loops. For multiple GPUs see [rank and device placement](../guides/distributed/distributed-training.en.md).

Other accelerators have their own toolchains and operator coverage. See [platform support](../guides/hardware/platform-support.en.md).
