# Performance and memory

[Contents](../index.en.md) · [中文](index.md)

Decide whether to improve startup, step time, throughput or peak memory. Fix the model, data, precision and device. Check outputs and gradients, then change one factor at a time.

| Question | Method |
| --- | --- |
| Why is the first step slow? | [Separate startup and steady state](benchmarking.en.md) |
| Where does time go? | [Inspect operations and timelines with jt.profile](profiling.en.md) |
| Why does GPU memory grow? | [Distinguish live tensors, caches and peaks](memory-optimization.en.md) |
| Did a change help? | [Compare implementations under matching conditions](comparison.en.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 2

benchmarking.en
profiling.en
memory-optimization.en
comparison.en
```
-->
