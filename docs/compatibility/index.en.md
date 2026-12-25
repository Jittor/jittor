# Torch compatibility

[Contents](../index.en.md) · [中文](index.md)

`jittor-compat` routes Torch-style calls into the Jittor graph and device backends. Select the interface your program uses, then compare outputs, gradients and updates on a fixed input.

| Your code uses | Support | Start here |
| --- | --- | --- |
| `torch.Tensor`, `nn.Linear`, `optim.SGD` | Full for the CPU workflow shown | [Python training](torch.en.md) |
| `import torch` | In-process activation and dedicated environment deployment | [Installation and imports](torch-shim.en.md) |
| `torch.nn.functional`, `torch.linalg`, `torch.fft`, `torch.autograd` | Partial, varies by operation, dtype and device | [Functions and methods](../api/torch.en.md) |
| `torch.autocast`, `torch.amp.GradScaler` | Partial | [CUDA mixed precision](../guides/mixed-precision.en.md) |
| `torch.compile`, `torch.profiler` | Partial | [Graph replay and profiling](torch.en.md) |
| `torch.distributed`, DDP, FSDP | Partial, backend and sharding dependent | [Distributed APIs](../api/torch-distributed.en.md) |
| `torch.utils.cpp_extension`, ATen, c10 | Partial source compatibility | [C++ and CUDA extensions](cpp-extensions.en.md) |
| `libtorch.so` binary interface | No binary replacement | [Porting extensions](cpp-extensions.en.md) |
| Triton, TileLang | Partial, native CUDA path | [Custom kernels](../notes/runtime/external-kernels.en.md) |

For Transformers, vLLM and other libraries, use the version combinations in the relevant [JittorEcosystem](https://github.com/JittorEcosystem) repository. These projects may use private APIs or dedicated kernels.

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 2

torch-shim.en
torch.en
cpp-extensions.en
```
-->
