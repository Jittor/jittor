# Choosing tests

[Contents](../index.en.md) · [中文](test-system.md)

Run from the repository root. The runner isolates native and Torch tests in separate processes with distinct compilation caches. Initial compilation makes cold runs slower than warm ones.

## First checks

```bash
python tools/run_test_suite.py --tier core
```

The core selection covers common tensors, differentiation, layers and frontend behavior. Also run targeted tests for the change.

The full `cuda` session checks cuTT registration, CuPy interoperability and
cuDNN frontend convolutions. Install `cupy-cuda12x` and `nvidia-cudnn-frontend`
for CUDA 12. Point `CUTT_PATH` to a verified, extracted cuTT 1.2 source tree
or explicitly allow the manifest download with `JT_AUTO_INSTALL_CUTT=1`.
Ordinary builds keep cuTT off by default. For targeted tests after `--`,
also set `JT_BUILD_USE_CUTT=1` to exercise cuTT.

nox sessions establish isolated state and caches. **Runs started concurrently by hand must also
use different `JITTOR_HOME` or `cache_name` values; the first build of a new JIT operation or
extension should run serially.**

## Before a pull request

```bash
python tools/run_test_suite.py --tier smoke
```

Smoke excludes known slow files. Reserve the full tier for questions about the entire tree. See `tests/_helpers/tiers.py` for selection rules. Check failures, skips and actual execution counts, especially files that ran nothing.

## Hardware test scheduling

| Session | CI status | Runner and trigger |
| --- | --- | --- |
| `cuda` | Automatic | CUDA runner. The `ci:cuda` label requests a PR run. |
| `optional` | Manual | GPU environment with optional packages installed. |
| `rocm` | Manual | Requires an AMD GPU and ROCm. |
| `mpi` | Manual | Requires an MPI launcher and compiler. |
| `nccl` | Manual | Requires at least two visible NVIDIA GPUs. |

Scheduling describes when checks run. For scope and interpretation see [isolation](test-isolation.en.md), [checking results](test-evidence.en.md) and [platform support](../../guides/hardware/platform-support.en.md).

## Process mode isolation

Native and Torch modes register different types, defaults and import paths. Use separate processes so registration in one test cannot change the next. For a PyTorch reference, confirm the module originates from PyTorch in a separate environment and compare with identical weights and inputs.
