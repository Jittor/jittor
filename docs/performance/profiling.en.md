# Profile a step with jt.profile

[Contents](index.en.md) · [中文](profiling.md)

Warm up outside the profiling region, then record one representative step. This CPU example produces a summary and a trace file.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.ones((128, 128))
def step():
    return (x @ x).mean()

step().sync()
with jt.profile(device=False, memory=True) as prof:
    loss = step()
print(prof.summary())
prof.export_chrome_trace("step.json")
assert loss.item() == 128
```

Open `step.json` in Perfetto to inspect the host thread and operation order. `device=False` disables device timing and retains host events. For NVIDIA GPUs enable CUDA, use `jt.profile()` and check CUPTI availability. Host launch time alone cannot tell you kernel duration.

## Interpret the summary

| Time category | Interpretation and next step |
| --- | --- |
| Python | Graph construction and Python work. Inspect loops, data preparation and small allocations. |
| JIT | Kernel lookup and compilation. Check for changing shapes or precision. |
| Device waits | Look for frequent scalar reads or NumPy conversions. |
| Device kernels | Sort by time and inspect the most expensive operations and input shapes first. |

The default synchronizes on entry and exit. With `sync=False` make sure the work actually runs inside the region. Use `stacks=True` for Python call sites. `jt.profile_scope` targets individual operators and may repeat and synchronize operations. Turn profiling off when measuring speedups.
