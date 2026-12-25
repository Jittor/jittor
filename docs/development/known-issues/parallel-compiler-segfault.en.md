# Diagnosing stalled or crashing builds

[Contents](../index.en.md) · [中文](parallel-compiler-segfault.md)

First identify the phase. Importing for the first time builds the core, while a new operation or shape can trigger kernel compilation. These stages use different forms of parallelism.

| Symptom | First checks |
| --- | --- |
| Import appears stalled | Check free space, write access and other processes using the same build lock. Check whether compiler processes are still active. |
| Crash on first use of an operation | Preserve failing inputs, traces and existing caches. Compare serial and parallel kernel builds in separate caches. |
| Only fails with concurrent tasks | Use a separate cache per job. Keep locks enabled and avoid clearing directories in use. |

Use `JT_USE_PARALLEL_OP_COMPILER` to vary operator compilation concurrency. Zero disables parallel operator builds and does not control the file compiler pool. See [environment variables](../../guides/environment.en.md) and [JIT caches](../testing/jit-cache.en.md).

The [original investigation](https://github.com/Jittor/jittor/blob/7d2d4d3dd47607aea8d639d3e4d9ff5615679fc5/docs/development/known-issues/parallel-compiler-segfault.en.md) preserves the historical reproducer and findings. Reproduce on the current version before applying those conclusions.
