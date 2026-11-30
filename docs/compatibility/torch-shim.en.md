# Install and deploy the Torch entry point

[Section contents](index.en.md) · [中文](torch-shim.md)

This page explains how an application finds the intended `torch` package and how compatibility activation works. First-time users should start with the [CPU training example](torch.en.md).

## Which packages to install

Core `jittor` provides the native computation runtime. `jittor-compat` provides the Torch frontend, deployment tools and shared compatibility mechanisms. Independent integration repositories supply project-specific patches.

For a source checkout, run from the repository root:

```bash
python -m pip install -e . -e ./compat
```

For wheels, install matching core and compatibility wheels with the same interpreter, respecting their metadata requirements. Genuine PyTorch and the compatibility package both provide `torch`; keep them in separate environments.

## Choose an activation method

For a script or notebook, explicitly activate before other Torch imports:

```python
from jittor.compat.shim import activate
activate()
import torch
```

`activate()` is process-wide and idempotent. Plain `import jittor` does not claim the `torch` namespace. A process that has imported genuine PyTorch cannot safely switch runtimes by activating afterward.

For an application that starts with `import torch`, deploy the entry point:

```bash
jittor-torch-shim
jittor-torch-shim --check
```

This command comes from `jittor-compat` and also deploys bundled third-party stubs and metadata. Do not copy only `torch/__init__.py`. After changing or upgrading compatibility resources, use `--check` to verify deployment.

`JITTOR_TORCH_SHIM=1` selects Torch mode but does not add uninstalled packages to Python's search path. Install the compatibility package first; setting the variable alone cannot fix `ModuleNotFoundError`.

## Optional torch_xla emulation

`jittor-compat` bundles a `torch_xla` client emulation so programs written against the PyTorch/XLA client API can run on Jittor. Because making `torch_xla` importable causes Transformers and Accelerate to treat the environment as XLA by default (unless `USE_TORCH_XLA=0` is set), `jittor-torch-shim` **omits** the `torch_xla` stub by default so ordinary CUDA/CPU users never need `USE_TORCH_XLA=0`.

When running PyTorch/XLA client programs, opt in explicitly with `--with-xla`:

```bash
jittor-torch-shim --with-xla
jittor-torch-shim --with-xla --check
```

It is not XLA: `distributed.xla_multiprocessing.spawn` gives each process one visible CUDA device, `core.xla_model` maps device/ordinal/rendezvous calls onto Jittor CUDA or CPU devices, and collectives exchange files through the rendezvous directory. There is no TPU, no XLA compilation, no SPMD sharding and no XLA FSDP. If you deployed with `--with-xla` and later run native CUDA jobs in the same environment, set `USE_TORCH_XLA=0`.

Launching matches upstream; `--num_cores` must not exceed the CUDA devices visible to the process, and a CPU-only host supports one process:

```bash
python examples/pytorch/xla_spawn.py --num_cores 2 train_script.py ...
```

## Caches and project extensions

By default, compatibility bootstrap preserves the caller's `HOME`, `XDG_CACHE_HOME`, `PIP_CACHE_DIR`, and `TMPDIR` (so `JITTOR_TORCH_KEEP_HOME=1` is no longer needed), reuses the user-level Jittor compilation cache together with `JITTOR_SHARED_CACHE` when `JITTOR_HOME` is unset, skips MPI/NCCL in single-process runs, and honors `CUDA_HOME` / `CUDA_PATH` for `nvcc` (so `JT_BUILD_NVCC_PATH`, `JT_BUILD_USE_MPI=0`, and `JT_BUILD_USE_NCCL=0` are no longer required).

- To isolate `HOME` and `TMPDIR` inside a per-project sandbox, opt in explicitly with `JITTOR_TORCH_ISOLATE_HOME=1` (or `activate(local_home=True)`).
- Set `JITTOR_TORCH_RUNTIME_ROOT` before starting the application when you need a fixed runtime location (the default is `${XDG_CACHE_HOME:-~/.cache}/jittor/torch-shim/`).
- Compatibility bootstrap no longer builds source extensions under the current working directory automatically on `import torch` / `activate()` (so `JITTOR_TORCH_SKIP_EXT_BUILD=1` is no longer needed). Opt in explicitly with `JITTOR_TORCH_AUTO_BUILD_EXT=1` or `activate(build_extensions=True)`. This does not imply that arbitrary PyTorch binary extensions can be loaded; keep compiler output when a build fails and check the integration repository's extension requirements.

## Downstream adapters

Install the integration you need using its [JittorEcosystem](https://github.com/JittorEcosystem) repository's instructions. Each repository maintains version constraints and device support. Installing an adapter does not establish support for every library feature.

Adapters register patches or extension discovery policies through `jittor.module_patches` and `jittor.external_backends`. See the [compatibility principles](../development/compatibility/principles.en.md) for ownership rules and the [architecture](../development/compatibility/torch-architecture.en.md) for implementation organization.

## Troubleshoot imports

| Symptom | Check first |
| --- | --- |
| `jittor.compat` cannot be found | Is `jittor-compat` installed for this interpreter, rather than only core `PYTHONPATH` being set? |
| `import torch` selects another runtime | Check the interpreter, environment and installation location; check whether genuine PyTorch was already imported. |
| Submodules are missing after deployment | Run `jittor-torch-shim --check` and inspect missing or inconsistent files. |
| A downstream version is rejected | Use a version supported by the integration repository instead of bypassing its check. |

`torch.__version__` may reflect the Jittor version; it does not establish that a particular native PyTorch release is installed. The deployment helper prints a command to inspect the entry point and Torch API version.


Independent Host validation can retain installed optional providers by setting `JITTOR_TORCH_DEPLOY_OPTIONAL_STUBS=0` in a fresh runtime directory. Only the Torch entrypoint and its metadata are deployed; optional stubs and flash-attn metadata are omitted. Public Python deployment/check helpers also accept `include_optional_stubs=False`. Default deployment and the existing `include_xla` option remain unchanged. This option does not delete files from an old deployment; use a fresh private directory.
