# Debug a Jittor program

[Contents](index.en.md) · [中文](debugging.md)

Reduce the problem to one input and one step. Record the Jittor version, input shape, dtype and device. When a CUDA issue disappears on CPU, preserve the original shape and precision on the failing device.

## Find the operation that failed

Jittor can build a graph and execute it later when a result is read. An error at `item()` may originate earlier. Insert `sync()` after a suspect step and enable synchronous execution in a local scope.

```python
import jittor as jt
import numpy as np

x = jt.array([[1.0, 2.0]])
with jt.flag_scope(sync_run=1):
    y = (x * x).sync()
    print(jt.__version__, y.shape, y.dtype, y.device)
    assert np.isfinite(y.numpy()).all()
    assert y.sum().item() == 5
```

Substitute the suspect expression for `x * x`. If values are already nonfinite, move the check earlier. At the first failure inspect divisors, logarithm inputs, index bounds and casts. Remove extra synchronization and host reads after debugging.

| Symptom | Next step |
| --- | --- |
| Import or compilation failure | Start at the first compiler error. Check the [toolchain](../getting-started/installation.en.md) and cache permissions. |
| Parameters do not change | Check whether the loss depends on the parameter, gradient tracking is enabled and the optimizer ran. With FP16 inspect [gradient scaling](mixed-precision.en.md). |
| Slow or stalled execution | Separate compilation, computation and waiting. Capture a step with [jt.profile](../performance/profiling.en.md). In distributed programs check the first exception on each rank. |
| Out of memory | Distinguish a one-step peak from gradual growth with [memory diagnostics](../performance/memory-optimization.en.md). |
