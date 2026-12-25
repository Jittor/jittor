# When does Jittor execute an expression?

How many kernels does it take to multiply a tensor by a scalar and add an offset twelve times? You will count them, inspect the compiled operation, and see what changes when Python reads an intermediate value. The examples use generated tensors and explicitly select the CPU. An installed copy of Jittor and a working compiler are sufficient. [Installation guide](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/getting-started/installation.en.html)

## Time the expression and the result separately

The first experiment creates two square matrices with 2,048 rows each. The first timer stops when Python gets a `jt.Var` representing their product. The second stops when a NumPy array containing the product is available to the caller. Before running the cell, predict which timer includes the cost of filling all 4,194,304 output entries.

<!-- cell:1 -->

Jittor can record a dependency before computing its value. Fetching the product forces the pending work needed for that result, including input initialization if still pending. The first execution can also involve JIT compilation or library setup. Building a second product with the same inputs lets you observe the effect of reusing initialized inputs and compiled code.

<!-- cell:2 -->

This time the second fetch refers to the **same** `Var`. Its value is already available. Look at the launch count as well as the elapsed time. Even with zero compute launches, producing a host array can take measurable time for a 16 MiB result. To measure repeated computation, build a new expression for each sample.

## Count the arithmetic inside a kernel

Each iteration of `chain` multiplies every element of a 512 × 512 tensor by 1.1 and adds 0.01. The Python loop describes twelve successive transformations. Jittor can combine compatible transformations into a single pass over the data. This is called *fusion*.

<!-- cell:3 -->

Read the two counts separately. `Count` records executions of a compiled kernel. Counting `OP:multiply` in its signature tells you how many multiplication operations are represented in that kernel. Multiplying the two accounts for kernels executed more than once. Twelve multiply operations can therefore appear alongside a much smaller launch count.

<!-- cell:4 -->

Find the addition and multiplication markers in the longest signature. It also carries information used to identify the generated code. Fusion boundaries depend on the graph and settings such as `jt.flags.fuse_op_limit`. As the chain grows, look for its operations spread across several entries.

## Read an intermediate value from Python

`broken_chain` takes a NumPy snapshot at every iteration and turns that snapshot into a new `Var`. The next multiplication therefore starts with a concrete host value. The compiler can no longer combine it with the work that produced the snapshot.

<!-- cell:5 -->

Compare the multiplication counts first. Once both implementations account for the same twelve steps, compare their launch counts. Fetching, allocating or wrapping new arrays, and making extra passes over memory can all affect elapsed time.

<!-- cell:6 -->

Both timed functions fetch their final result. The ratio compares those two complete paths on your machine. The minimum of several samples helps reduce interference from unrelated work. It does not identify how much time each individual launch or copy consumed.

<!-- cell:7 -->

The logging example gets a Python number from an intermediate mean on each iteration. That reduction needs all the elements produced so far. Check the timing boundaries here. If the quiet function only returns a `Var`, its timer can stop after graph construction, while the logging function has already executed work. To compare completed iterations, fetch the final tensor in both timed functions. Keep the reductions in mind when interpreting the difference.

<!-- cell:8 -->

`item()` requires one element. The failed call on a 512 × 512 tensor shows why logging code usually reduces to a scalar first. In a training loop, choose a reporting interval and read the scalar only when you will use it. Printing a tensor's contents also requires evaluating it.

## Separate cached code from cached values

The next expression changes the chain length and constants. Its first execution may require new code. The second builds a fresh result and can reuse a matching compiled implementation.

<!-- cell:9 -->

<!-- cell:10 -->

A kernel that takes its extents at run time can work for several sizes. Shape specialization, changes of rank, dtype, backend, or fusion plan can change what is compiled. Timings alone cannot establish whether two graphs used the same kernel.

<!-- cell:11 -->

`jt.flags.cache_path` locates the disk cache. Restarting Python can leave compiled code available even though every tensor in the new session is fresh. For a steady-state comparison, warm up each shape and branch, then time the same work with the same completion boundary. On CPU, `v.sync()` evaluates a particular result and `jt.sync_all()` evaluates pending live work. A bare `jt.sync()` has no tensors to evaluate. For an accelerator wall-clock measurement, use a device barrier such as `jt.sync_all(True)` before starting and before stopping the clock.

**Try it.** Increase the chain length, predict the multiplication count, and inspect the first point at which the launch count changes. Then insert just one host read halfway through the chain. Compare the new signatures with those of the uninterrupted chain. For whole-step timing and memory measurements, continue to [Profiling](profiler.en.md).
