# Diagnose GPU memory use

[Contents](index.en.md) · [中文](memory-optimization.md)

Check whether memory runs out on the first step or grows with each step. For the former, reduce the peak. For the latter, check whether lists, callbacks or logs retain tensors from earlier iterations.

## Read the current GPU memory pool

```python
import jittor as jt

jt.flags.use_cuda = 1
device = jt.current_device()

def report():
    jt.sync_all(True)
    used = jt.core.device_memory_used(device)
    reserved = jt.core.device_memory_reserved(device)
    print(round(used / 2**20, 2), round(reserved / 2**20, 2))

report()
x = jt.ones((2048, 2048), dtype="float32").sync()
assert str(x.device).startswith("cuda")
report()
del x
jt.gc()
report()
```

Each line shows used and reserved MiB. The FP32 payload is 16 MiB. The allocator works in blocks and temporary buffers may affect the readings. Once the last reference disappears the pool can keep free blocks for reuse. `nvidia-smi` also includes driver context and other library allocations.

## Choose an intervention

| Symptom | Try first | Tradeoff |
| --- | --- | --- |
| First step runs out of memory | Reduce batch or sequence length and check [mixed precision](../guides/mixed-precision.en.md). | Batch statistics or numerical precision can change. |
| Used memory grows each step | Keep scalar losses for logging and use `jt.no_grad()` for inference. | Scalar reads may wait for work. Log less often. |
| Only reserved memory grows | Retry with fixed shapes. Use the [profiler](profiling.en.md) to inspect live tensors at peak. | Frequent cache clearing can increase allocation overhead. |
| Optimizer state or weights dominate | Consider [ZeRO-1](../guides/distributed/native-zero-optimizer.en.md) or [FSDP](../guides/distributed/native-fsdp.en.md) on multiple GPUs. | Extra communication. |

`jt.clean_graph()` cuts gradient paths. Do not call it before a pending backward pass.

The `JT_SAVE_MEM` option from older tutorials rebuilds the core with unfinished memory swapping support. Avoid it for routine training. Try the changes above and remeasure peak usage and latency on the same batch.
