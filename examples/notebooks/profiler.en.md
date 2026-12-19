# Measure a training step on CPU or GPU

When a step feels slow, start with a question you can measure. How long does it take to complete? Which operation accounts for the time? How much tensor memory is live at the busiest instant? You will answer these questions for a small fully connected network using generated data. Run the main experiments on CPU with Jittor installed. One optional experiment measures memory on a CUDA device. [Installation guide](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/getting-started/installation.en.html)

## Put the timer around completed work

The first loop records expressions for multiplying two 512 × 512 matrices. Each iteration replaces `c`, so earlier results can go unused. The second loop demands each product before moving to the next one. Predict which loop gives a meaningful latency per completed matrix product.

<!-- cell:1 -->

On CPU, `c.sync()` evaluates the dependencies of `c`. It avoids the extra cost of producing a NumPy array for Python. To time a region that updates several live tensors, use `jt.sync_all()` to flush pending graph work. On CUDA, host return and device completion can occur at different times. Use `jt.sync_all(True)` before starting a wall-clock timer and again before stopping it when measuring completed GPU work.

<!-- cell:2 -->

A bare `jt.sync()` has an empty list of tensors to evaluate. In the CPU example the still-live 1,024 × 1,024 product is demanded by the subsequent `jt.sync_all()`. The two intervals measure different things whatever their ratio happens to be on your machine.

## Rank the executed operations

The network maps 128 rows with 256 features to 512 hidden features, applies ReLU, then projects back to 256. Squaring and averaging the outputs gives one scalar. Start the kernel profiler before constructing the workload and make the result available before stopping it.

<!-- cell:3 -->

<!-- cell:4 -->

The report begins with column names. Sorting the subsequent rows by `TotalTime` identifies large contributors to this profiling run. Raw time fields are in nanoseconds, so dividing by one million gives milliseconds. Compare `Count` and `AvgTime` for the top row. A single expensive operation and a cheap operation called repeatedly suggest different experiments. The bandwidth and compute columns can help you decide what to investigate next. Fused kernels may have long names describing several operations.

`jt.profiler` synchronizes individual operations for measurement. Summing these times gives a different quantity from the normal elapsed time of a whole step, where graph construction, scheduling, and device work may overlap.

## Warm up before comparing implementations

<!-- cell:5 -->

The five 448 × 448 products use the same shape and operation. The first can include input initialization, JIT compilation, and library setup. Compiled kernels can survive process restarts in the printed cache directory, so a small first-call penalty is also plausible. For steady-state measurements, run representative shapes and branches before timing them. When startup matters, report its time separately along with whether the cache was already populated.

## Read memory counters at the right level

<!-- cell:6 -->

The new 1,024 × 1,024 float32 tensor has a 4 MiB payload. `device_memory_used(-1)` reports live host allocations managed by Jittor. `device_memory_reserved(-1)` includes memory the pool holds for reuse. If a suitable free block already exists, creating the tensor can increase the used amount without increasing the reserve. Other live tensors in this session also contribute to both totals.

<!-- cell:7 -->

`get_mem_info()` returns an object whose fields report pool totals and hardware capacity. System tools that report resident process memory include other allocations too. The CUDA total can combine multiple devices. Use the per-device queries for a question about a particular GPU.

<!-- cell:8 -->

This optional peak-memory experiment requires a working CUDA device. Enable CUDA execution for the workload and select the same device you query. The earlier setup selects CPU. Restore that setting before continuing the CPU measurements. Enable memory profiling *before* creating the tensors whose lifetimes you want to inspect. Reading a current counter after a step can miss an intermediate that peaked and was freed during the step. For an allocator high-water mark over a chosen interval, reset `jt.core.reset_device_memory_peak(device)` at its start and read `jt.core.device_memory_peak(device)` at its end.

## Inspect one step in context

<!-- cell:9 -->

`jt.profile()` records a region as a whole. Read `prof.bound` with the host-time table to see whether the available evidence points to work on the host or device. `prof.memory` describes allocations over that interval. Device timing on NVIDIA GPUs depends on CUDA and CUPTI support. You can export a Chrome trace and open it in Perfetto to relate host operations to the timeline. [Profiling reference](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/performance/profiling.en.html)

<!-- cell:10 -->

The last cell measures a training step including the optimizer update. It warms up, measures twenty steps together, divides their elapsed time by twenty, then profiles one more step in detail. This gives a throughput-oriented average alongside a diagnostic snapshot. The input is already in memory, so include batch loading inside your measurement if you need end-to-end throughput for an actual dataset.

**Try it.** Double the batch size while keeping the layer widths fixed. Compare time per example, peak allocated bytes, and the operation with the largest total time. For an unexpected memory increase, check whether a list of saved losses or outputs keeps previous steps alive. For a model dominated by matrix operations, a further experiment is to repeat the measurements after checking accuracy with [Mixed precision](mixed_precision.en.md).
