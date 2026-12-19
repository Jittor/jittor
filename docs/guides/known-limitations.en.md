# Limitations and alternatives

[Contents](index.en.md) · [中文](known-limitations.md)

Look up the symptom below. See [platform support](hardware/platform-support.en.md) before choosing hardware.

| Symptom | Likely cause | What to try |
| --- | --- | --- |
| Precision changes on NumPy import | Automatic conversion can narrow 64-bit values to 32 bits | Specify the dtype at construction and inspect `dtype`, especially for large integer indices. |
| Broadcast addition is slow | Adding a bias to every row requires mapping each output position to a bias element. Shape and memory layout affect cost. | [Profile](../performance/profiling.en.md) first. For a reused view, compare total time and peak memory after one contiguous copy. Avoid materializing an entire bias matrix by default. |
| First call is slow | New shapes or types may trigger compilation or algorithm selection | Measure the first call separately from [steady-state timing](../performance/benchmarking.en.md). |
| GPU memory remains high after releasing tensors | The pool may keep free blocks, or references may still hold tensors | Compare [used and reserved bytes](../performance/memory-optimization.en.md) and inspect lists of saved losses. |
| Complex or higher derivatives fail | Coverage depends on operation, device and derivative order | Check [complex operations](../notes/numerics/complex-dtype.en.md) and test each derivative order separately. |
| Prebuilt Torch extension fails to load | Binary dependencies on PyTorch | Rebuild portable sources with [compatibility headers](../compatibility/cpp-extensions.en.md). |

If the issue persists, use the [debugging guide](debugging.en.md) to isolate a small input and record the device, shape, dtype and full error.
