# Finding out where a tensor lives

Suppose a training loop computes a loss on a GPU and you want to print it. How much data will Python read? Will the next operator still find its input on the GPU? This tutorial follows a Var from a lazy expression to allocated storage, then compares three ways of reading its data. You can do the first experiments on any [Jittor installation](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/getting-started/installation.en.html). The optional CUDA cells require a working CUDA backend and a visible GPU.

## Select a backend for an experiment

<!-- cell:1 -->

The first line of output reports the current `use_cuda` setting in your process. Use `jt.flag_scope(use_cuda=0)` to run a CPU experiment. Calling `sync()` inside the scope materializes the requested result while that setting is active. Leaving the scope restores the previous flag value.

<!-- cell:2 -->

The second experiment should report `cpu`. Keeping both construction and materialization in the same scope makes it easy to compare runs. Simply changing a flag tells you which backend is selected for execution. To find the allocation belonging to an existing Var, inspect that Var directly.

## Distinguish allocation, device name, and index

<!-- cell:3 -->

Read the three fields together. `location()` describes current storage, with values including `none`, `cpu`, `device`, and `disk`. The `device` property gives a device name such as `cpu` or `cuda:0`. The integer `device_id` identifies an index and can survive a copy to CPU. An index of zero by itself cannot establish that a GPU kernel ran.

<!-- cell:4 -->

Before synchronization, the expression for this matrix can exist without an allocation. In that state `location()` reports `none`, and `device` can already describe the intended placement. After `sync()`, the CPU result has storage. Checking the shape alone would give the same dimensions at both stages.

## Request a device copy

The next examples are optional. Choose a valid CUDA index on your machine for calls that name a device. Index 0 refers to the first GPU visible to this process.

<!-- cell:5 -->

Use `.cuda()` for the current CUDA device, `.cuda(i)` for an integer index, or `.to("cuda:i")` with the desired index in the string. Keep the returned Var. Use the full device spelling for `.to()` to avoid confusing a device request with a type conversion.

<!-- cell:6 -->

The CPU copy and GPU source are separate Vars. Synchronize both, then read their locations. The CPU copy can remember the source index for a return trip, even though its current storage is on the host. Keeping both names also lets you decide explicitly which copy the next operator should consume.

## Read a device result from Python

<!-- cell:7 -->

Inspect the source location immediately before and after `numpy()`. Fetching the values of a CUDA Var produces a host copy and leaves its materialized source on the GPU. Displaying a Var or converting it to a Python list can also require synchronization and a host copy. A float32 array of ten million elements contains about 40 MB of values. Even when placement stays the same, reading that much data in every iteration adds work.

<!-- cell:8 -->

For a training metric, reduce on the device first. Here the sum of a `(1024, 1024)` matrix of ones is 1,048,576. Calling `item()` on the result transfers just the scalar value to Python. Inspecting an indexed element also leaves the base Var resident. Keep scalar reads at the points where the host actually needs the answer.

## Interpret allocator memory

<!-- cell:9 -->

This optional allocation requires room for a 64 MiB float32 tensor plus runtime allocations. Skip it on a small GPU. Dropping the Python reference makes the storage eligible for reuse once the outstanding work and other references allow it. Jittor's allocator can keep free blocks for later tensors. A process may therefore retain a large driver-reported allocation even after its live tensor count falls. `jt.clean()` can release unused cache, while live tensors and the CUDA context still require memory.

## Diagnose your own tensor

<!-- cell:10 -->

Try the final probe first on CPU. On a CUDA installation, repeat it under a CUDA scope, inspect the location before and after synchronization, and fetch one reduction result. Record the flag, device name, and location separately. These observations tell you where the expression was evaluated, whether storage exists, and how much data you asked Python to read. For timing boundaries and memory measurements, continue with [Profiling and memory](profiler.en.md).
