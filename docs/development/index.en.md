# Contributing to Jittor

[Contents](../index.en.md) · [中文](index.md)

This section is for contributors working on the framework, devices or documentation. For model training see the [user guides](../guides/index.en.md). For application errors start with [debugging](../guides/debugging.en.md).

## First contribution

- [Contributing code and documentation](contributing.en.md)
- [System architecture and execution overview](architecture-overview.en.md)
- [Repository layout](repository-layout.en.md)
- [Source architecture and module boundaries](source-architecture.en.md)
- [Choosing tests](testing/test-system.en.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

contributing.en
architecture-overview.en
repository-layout.en
source-architecture.en
testing/test-system.en
```
-->

## Operators and device backends

To write user-facing custom operators without modifying the framework core, start with the [Custom operator developer guide](../notes/runtime/custom-operators.en.md).

- [Build and runtime variables](runtime/environment-reference.en.md)
- [Native runtime, state and submission](runtime/native-runtime.en.md)
- [Native storage layout contract](runtime/storage-layout.en.md)
- [Operator registration, dispatch and fallback](runtime/operator-dispatch.en.md)
- [JIT operator source contract](runtime/jit-operator-source.en.md)
- [Backend builds and runtime resources](backends/backend-build.en.md)
- [ACL backend contracts](backends/acl-backend-contracts.en.md)
- [Static graph replay and training-step capture](runtime/static-graph-replay.en.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

runtime/environment-reference.en
runtime/native-runtime.en
runtime/storage-layout.en
runtime/operator-dispatch.en
runtime/jit-operator-source.en
backends/backend-build.en
backends/acl-backend-contracts.en
runtime/static-graph-replay.en
```
-->

## Maintaining Torch compatibility

- [Layered architecture of Torch compatibility: one computation graph, multiple frontends](compatibility/torch-architecture.en.md)
- [Torch frontend ownership and dtype boundaries](compatibility/frontend-boundaries.en.md)
- [How PyTorch calls lower quickly to IR: key technical points](compatibility/torch-lowering.en.md)
- [Torch install transactions](compatibility/install-transactions.en.md)
- [Torch Compatibility Principles](compatibility/principles.en.md)
- [Reporting third-party library support](testing/downstream-scorecards.en.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

compatibility/torch-architecture.en
compatibility/frontend-boundaries.en
compatibility/torch-lowering.en
compatibility/install-transactions.en
compatibility/principles.en
testing/downstream-scorecards.en
```
-->

## Testing and troubleshooting

- [Numerical, gradient and coverage evidence](testing/test-evidence.en.md)
- [Test isolation, skips and completion](testing/test-isolation.en.md)
- [JIT cache and test duration diagnosis](testing/jit-cache.en.md)
- [Error categories](runtime/error-categories.en.md)
- [Asynchronous error diagnostics contract](runtime/async-error-diagnostics.en.md)
- [NPU defect and performance record templates](testing/npu-validation-templates.en.md)
- [Diagnosing stalled or crashing builds](known-issues/parallel-compiler-segfault.en.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

testing/test-evidence.en
testing/test-isolation.en
testing/jit-cache.en
runtime/error-categories.en
runtime/async-error-diagnostics.en
testing/npu-validation-templates.en
known-issues/parallel-compiler-segfault.en
```
-->
