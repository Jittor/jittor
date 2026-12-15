# Comparing Performance with Other Frameworks

[Section contents](index.en.md) · [中文](comparison.md)

Jittor executes asynchronously and compiles operators on first use. A meaningful benchmark
must therefore **separate compilation from steady-state execution** and synchronize the
device before and after the measurement interval.

Choose the tool for the comparison: use [benchmarking](benchmarking.en.md) for local operations and cross-commit ASV results, or the [Torch comparison suite](https://github.com/JittorEcosystem/jittor-benchmark/blob/main/benchmarks/torch_compat/README.md) in [JittorEcosystem/jittor-benchmark](https://github.com/JittorEcosystem/jittor-benchmark) for the same `import torch` workload in two interpreters. Library-specific workloads belong to the corresponding ecosystem repository.

## Prepare a fair comparison

First match weights, inputs, dtype, precision settings, training/evaluation mode and device. Compare outputs and, for training, the requested gradients outside the timing window. A successful timed run alone does not establish numerical parity.

## Time a local inference workload

The following example measures synchronized inference iterations after warmup. It includes the synchronization cost of every iteration; use that same policy on the reference side. Set the execution backend deliberately and record it.



```python
import time

import jittor as jt
from jittor.models import resnet50

jt.flags.use_cuda = int(jt.has_cuda)
warmup = 10
repetitions = 100
batch_size = 8

data = jt.random((batch_size, 3, 224, 224))
model = resnet50()
model.eval()

jt.sync_all(True)
for _ in range(warmup):
    model(data).sync()
jt.sync_all(True)

start = time.perf_counter()
for _ in range(repetitions):
    model(data).sync()
jt.sync_all(True)
elapsed = time.perf_counter() - start

print("Jittor images/s:", repetitions * batch_size / elapsed)
```

Use **the same** warmup count, input shapes, dtype, eval mode, accelerator, library versions,
and synchronization policy for every framework. **Do not compare Jittor's first compilation
against another framework's warm cache.**

## Verify numerical agreement first

Being faster while computing a different model is meaningless. Before timing:

1. pass identical parameters and input values;
2. compare outputs **outside** the timing interval;
3. choose tolerances appropriate for the dtype and backend;
4. confirm both processes use the intended accelerator;
5. watch memory, so swapping or allocation pressure does not slow only one side.

Call `torch.cuda.synchronize()` before and after the measurement loop on the PyTorch side,
and `jt.sync_all(True)` at the same points on the Jittor side. Verify these fairness
invariants so configuration differences are not mistaken for framework speedups:

- **Align backend and math flags**: keep `cudnn_benchmark`, TF32, and `dtype` settings identical on both sides. Note that Jittor defaults to `cudnn_benchmark=-1` (auto-tuning enabled), whereas reading `torch.backends.cudnn.benchmark` in `jittor-compat` currently returns a static `False`; always **assign** `torch.backends.cudnn.benchmark = True` (or `False`) explicitly on both sides (the setter forwards to `jt.cudnn.set_benchmark`) rather than reading the getter to verify alignment;
- **Compare strong baselines**: when benchmarking `torch.compile`, check both `reduce-overhead` and `max-autotune` on the reference side and report graph break counts honestly;
- **Report complete single-commit evidence**: measure from one commit SHA across repeated rounds and report steady-state median latency, peak VRAM, cold compile/warmup time, numerical parity, hardware/software versions, exact command, and dispersion.

CPU comparisons **must pin threads** (`OMP_PROC_BIND=close`, `OMP_PLACES=cores`): the same
unpinned step can measure two clusters that differ by 25%, enough to invert the conclusion.
For measured numbers see ["CPU thread pinning" in
Benchmarking](benchmarking.en.md).

## Why the GPU sits idle

If kernels are faster but the whole step is slower, the usual cause is that CPU graph
construction and device computation do not overlap. See
[pipelined lazy execution](../notes/runtime/pipelined-execution.en.md), which explains `auto_flush_ops` and its memory tradeoff.
