# Install and import the Torch frontend

[Contents](index.en.md) · [中文](torch-shim.md)

Install matching packages in a dedicated environment. PyTorch and the compatibility frontend both provide `torch`. Use separate environments for comparisons.

Follow the [installation guide](../getting-started/installation.en.md) for the core package first. Stay at the root of that same checkout and run the following command.

```bash
python -m pip install ./compat
```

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

Run these commands in the dedicated virtual environment to deploy and check the import entry points. Repeat after upgrading the package.

```bash
jittor-torch-shim
jittor-torch-shim --check
```

New processes can import `torch` directly. Normally `JITTOR_TORCH_SHIM` is unnecessary. If the module is missing, check the Python interpreter and installation path. Add `--with-xla` only for applications that need the `torch_xla` client API. It uses CPU or CUDA and provides no TPU, XLA compiler or SPMD sharding.
