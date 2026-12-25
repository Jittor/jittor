# Install and import the Torch frontend

[Contents](index.en.md) · [中文](torch-shim.md)

Install matching packages in a dedicated environment. PyTorch and the compatibility frontend both provide `torch`. Use separate environments for comparisons.

Follow the [installation guide](../getting-started/installation.en.md) for the core package first. Stay at the root of that same checkout and run the following command.

```bash
python -m pip install ./compat
```

Install matching core and compatibility wheels with the same interpreter. The compatibility wheel keeps its `torch` entry in a private directory. A path-only `jittor_compat_entry.pth` appends that directory to the search path. A real PyTorch installation in the same virtual environment’s standard site directory takes precedence. With only the compatibility frontend installed, `import torch` selects Jittor. Python does not process `.pth` files in a `pip --target` directory added only via `PYTHONPATH`. Use explicit activation there.

When both runtimes are installed, each process that uses the frontend must call `activate()` before importing Torch or packages that load it. To switch back to PyTorch, start a fresh process and import Torch directly. The two wheels own disjoint files in either installation order.

## When you control imports

Call `activate()` before importing anything that depends on Torch. It affects the current process. Restart a notebook kernel if it already imported PyTorch.

```python
from jittor.compat.shim import activate
activate()
import torch

print(torch.__file__)
assert torch.ones(3).sum().item() == 3
```

## When applications import torch at startup

Use the following commands only in a dedicated environment that needs environment-wide stubs and metadata. Deployment checks ownership before writing and rejects collisions with installed distributions. Removing a wheel leaves manually deployed files in place.

```bash
jittor-torch-shim
jittor-torch-shim --check
```

Run `--check` after upgrading. Use a fresh environment without manual deployment when installing alongside PyTorch.

`JITTOR_TORCH_SHIM=1` selects Torch mode but does not add uninstalled packages to Python's search path. Install the compatibility package first; setting the variable alone cannot fix `ModuleNotFoundError`.

## Optional torch_xla emulation

`jittor-compat` bundles a `torch_xla` client emulation so programs written against the PyTorch/XLA client API can run on Jittor. Because making `torch_xla` importable causes Transformers and Accelerate to treat the environment as XLA by default (unless `USE_TORCH_XLA=0` is set), `jittor-torch-shim` **omits** the `torch_xla` stub by default so ordinary CUDA/CPU users never need `USE_TORCH_XLA=0`.

When running PyTorch/XLA client programs, opt in explicitly with `--with-xla`:

```bash
jittor-torch-shim --with-xla
jittor-torch-shim --with-xla --check
```

It is not XLA: `distributed.xla_multiprocessing.spawn` gives each process one visible CUDA device, `core.xla_model` maps device/ordinal/rendezvous calls onto Jittor CUDA or CPU devices, and collectives exchange files through the rendezvous directory. There is no TPU, no XLA compilation, no SPMD sharding and no XLA FSDP. If you deployed with `--with-xla` and later run native CUDA jobs in the same environment, set `USE_TORCH_XLA=0`.

Launch worker processes through `torch_xla.distributed.xla_multiprocessing.spawn`; `nprocs` must not exceed the CUDA devices visible to the process, and a CPU-only host supports one process:

```python
import torch_xla.core.xla_model as xm
import torch_xla.distributed.xla_multiprocessing as xmp


def worker(rank):
    device = xm.xla_device()
    print(rank, device)


xmp.spawn(worker, nprocs=1)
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
