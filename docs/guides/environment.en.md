# Common settings

[User guides](index.en.md) · [中文](environment.md)

**For normal installation and training, leave the Jittor environment variables unset.** Follow the [CPU or CUDA quickstart](../getting-started/quickstart.en.md). In a standard installation Jittor finds the compiler, creates a cache, and reuses compiled kernels. Choose CPU or CUDA in your program before creating the model.

## When to change a setting

| Situation | Setting | What to expect |
| --- | --- | --- |
| You want a CPU-only build on an accelerator host | `JT_BACKEND=cpu` | Skips accelerator discovery. You can still choose CPU in Python on a machine with a working CUDA installation. |
| Your default disk is full or read-only | `JITTOR_HOME` | Set a writable root for the cache. A new directory starts cold, so the first run can take longer. |
| A machine has several CUDA toolkits | `JT_BUILD_NVCC_PATH` | Select the intended nvcc executable. If it is missing, install the compiler first. Setting an empty string disables NVIDIA compiler detection. |
| A job needs a subset of the GPUs | `CUDA_VISIBLE_DEVICES` | The CUDA runtime limits and renumbers the visible devices. If a scheduler assigned GPUs, keep its setting. |
| An error appears after the operation that caused it | `JT_SYNC_RUN=1` | Wait after launches to find the failing operation. Unset it before [timing](../performance/benchmarking.en.md). |
| You suspect the backend delegated an operation to CPU | `JT_BACKEND_FALLBACK=error` | Reject unsupported operations that request fallback. Also inspect the result’s storage after synchronization. |

## Apply a temporary change

Choose one setting before starting Python. For example, if you need to isolate a CPU build on Linux, the following command affects only this invocation.

```bash
JT_BACKEND=cpu python -m jittor.selftest
```

For changes to a part of a program use a supported runtime flag scope. It restores the previous setting on exit. Build choices require a new interpreter. In a notebook, restart the kernel after changing the launch environment.

Leave process ranks and communication addresses to the [launcher](distributed/distributed-training.en.md). For logging, device-specific options, or maintaining a deployment, see the [full configuration reference](../development/runtime/environment-reference.en.md).
