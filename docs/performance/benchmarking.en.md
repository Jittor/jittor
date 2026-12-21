# Measure execution time

[Contents](index.en.md) · [中文](benchmarking.md)

The first run may compile a kernel. Report first-call latency, the steady-state median and input shapes together. This CPU example measures latency from submission to a ready result.

```python
from statistics import median
from time import perf_counter
import jittor as jt

jt.flags.use_cuda = 0
x = jt.ones((256, 256)).sync()

def measure():
    start = perf_counter()
    result = (x @ x).mean()
    jt.sync_all(True)
    elapsed = (perf_counter() - start) * 1000
    assert result.item() == 256
    return elapsed

first = measure()
for _ in range(3):
    measure()
print("first (ms)", first, "median (ms)", median(measure() for _ in range(10)))
```

The first call may reuse a disk cache. To measure a fresh start use a separate `JITTOR_HOME` and include import time. Wait for device completion when timing CUDA latency. For throughput synchronize around a group of consecutive training steps and divide total samples by elapsed seconds.
