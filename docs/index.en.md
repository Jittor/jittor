# Jittor documentation

[中文](index.md)

Build a model in Python, compute gradients and train on CPUs or accelerators. Jittor groups tensor operations into a graph, fuses compatible operations and caches the kernels it compiles on demand.

## Start here

1. [Install Jittor](getting-started/installation.en.md) for CPU or NVIDIA GPU and check the device and result of your first computation.
2. [Train a linear model](getting-started/quickstart.en.md) on four samples and test its prediction on a new input.
3. [Choose a tutorial](tutorials/index.en.md) to load data, save a model or reuse PyTorch code.

## Find a task

| Goal | Where to start |
| --- | --- |
| Select hardware, precision and parallelism | [User guides](guides/index.en.md) · [Support matrix](guides/hardware/platform-support.en.md) |
| Port a model or C++ extension | [Torch](compatibility/index.en.md) |
| Investigate errors, latency or memory pressure | [Debugging](guides/debugging.en.md) · [Performance](performance/index.en.md) |
| Look up functions, arguments and settings | [API](api/index.en.md) · [Environment variables](guides/environment.en.md) |
| Understand graphs, automatic differentiation and JIT | [Core concepts](notes/index.en.md) |
| Contribute or review changes | [Development](development/index.en.md) · [Project](project/index.en.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 2

getting-started/index.en
tutorials/index.en
guides/index.en
compatibility/index.en
performance/index.en
api/index.en
notes/index.en
development/index.en
project/index.en
```
-->
