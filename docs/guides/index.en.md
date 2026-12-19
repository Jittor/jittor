# User guides

[Contents](../index.en.md) · [中文](index.md)

Start with the [single-device example](../getting-started/quickstart.en.md), then choose a task for your program.

## Hardware and configuration

[Platform support](hardware/platform-support.en.md) · [Limitations and alternatives](known-limitations.en.md) · [Environment variables](environment.en.md)

Choose instructions for your device, precision and operators. [CPU / CUDA](../getting-started/installation.en.md) · [Ascend 910B](hardware/ascend-910b.en.md) · [Ascend 310P](hardware/ascend-310p.en.md) · [ROCm](hardware/rocm.en.md) · [Corex](hardware/corex.en.md)

## Train a model

| What you need | Use | What changes |
| --- | --- | --- |
| Reduce bandwidth for eligible operations | [Mixed precision](mixed-precision.en.md) | Selected operations run in FP16 or BF16 |
| Process different samples on multiple GPUs | [DDP / MPI](distributed/distributed-training.en.md) | Split the batch and synchronize gradients |
| Adam state is too large | [ZeRO-1](distributed/native-zero-optimizer.en.md) | Shard optimizer state |
| A model replica exceeds device memory | [FSDP](distributed/native-fsdp.en.md) | Shard parameters and gather before computation |
| A linear layer is too large | [Tensor parallelism](distributed/native-tensor-parallel.en.md) | Split features across ranks |
| Save or resume distributed training | [Sharded checkpoints](distributed/native-sharded-checkpoint.en.md) | Store tensor shards and metadata |

## Diagnose and extend

- [Debugging and numerical checks](debugging.en.md) · [Profile time and memory](../performance/index.en.md)
- [Run Python models in C++](cpp-console.en.md) · [Build Torch extensions](../compatibility/cpp-extensions.en.md)
- [Triton / TileLang](../notes/runtime/external-kernels.en.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 2

hardware/platform-support.en
known-limitations.en
hardware/ascend-910b.en
hardware/ascend-310p.en
hardware/rocm.en
hardware/corex.en
mixed-precision.en
distributed/distributed-training.en
distributed/native-zero-optimizer.en
distributed/native-fsdp.en
distributed/native-tensor-parallel.en
distributed/native-sharded-checkpoint.en
debugging.en
cpp-console.en
environment.en
```
-->
