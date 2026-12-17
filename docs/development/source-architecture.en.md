# Source architecture and module boundaries

[Section contents](index.en.md) · [中文](source-architecture.md)

Use this page to decide where a change belongs, then follow the relevant implementation contract. For system architecture diagrams and the C++/backend source map, read [system architecture overview](architecture-overview.en.md); for checkout and package boundaries, read [repository layout](repository-layout.en.md).

| Change | Detailed contract |
| --- | --- |
| Native runtime, state and submission | [Native runtime, state and submission](runtime/native-runtime.en.md) |
| Operator registration, dispatch and fallback | [Operator registration, dispatch and fallback](runtime/operator-dispatch.en.md) |
| Torch frontend ownership and dtype boundaries | [Torch frontend ownership and dtype boundaries](compatibility/frontend-boundaries.en.md) |
| Backend builds and runtime resources | [Backend builds and runtime resources](backends/backend-build.en.md) |

The contracts retain their original review baseline `e3c369acb`; reorganizing this text does not renew hardware validation.

## Principles

1. **One physical owner.** A public domain is an ordinary package; it **no longer has a second
   private tree hiding the real implementation**.
2. **Imports follow ownership.** Implementation metadata and tracebacks report **the module
   that owns that code**. Re-export modules do not recursively rewrite `__module__`.
3. **Composition stays shallow.** A package's `__init__.py` composes and exports public names;
   large implementations live in meaningful submodules.
4. **Runtime paths are contracts.** C++/CUDA resources loaded by the compiler move only
   together with an explicit compiler and packaging migration.
5. **Compatibility is layered.** Framework-native capabilities, reusable compatibility
   mechanisms, import shims and downstream integrations each have a different owner.
6. **Every move preserves behaviour.** A refactor preserves public names, promised callable
   identity, pickle behaviour within the supported range, backend dispatch, and targeted
   regression coverage.

## Current domain partitioning

```text
python/
├── jittor/
│   ├── __init__.py              # root composition and runtime initialization
│   ├── __init__.pyi             # typing surface for the public root
│   ├── _core/                   # implementation domain of the native Python API
│   │   ├── api.py               # explicit composition after the compiled core boots
│   │   ├── var.py               # tensor construction, operations and Var bindings
│   │   ├── module.py            # Module, and parameter/buffer ownership
│   │   ├── function.py          # custom autograd contexts and gradient hooks
│   │   ├── hooks.py             # removable handles and hook support
│   │   ├── flags.py             # native scopes and shared runtime state
│   │   ├── arg_policy.py        # explicit unsupported/ignored argument policy
│   │   └── diagnostics.py       # logging, profiling, process scopes and exit cleanup
│   ├── _runtime/
│   │   ├── core_api.py          # same-object historical alias of _core.api
│   │   ├── composition.py       # explicit namespace publication
│   │   ├── install_order.py     # ordered installer registration and validation
│   │   └── state.py             # injected native Flags view, no bootstrap-time import
│   ├── serialization/
│   │   └── native.py            # native save/load and safe pickle implementation
│   ├── build/                   # compiler/bootstrap implementation ownership
│   │   ├── compiler.py          # startup state and build orchestration
│   │   ├── codegen.py           # source generation for native bindings/registration
│   │   ├── compilation.py       # compilation and custom extension operations
│   │   └── utils/               # standalone utilities, imported as jittor_utils
│   ├── contrib/                 # contributed algorithms and composition helpers
│   │   ├── ccl/                 # connected-component labeling
│   │   ├── loss3d/              # Chamfer and earth mover's distance losses
│   │   ├── math_util/           # gamma functions and shared native resources
│   │   └── einops/              # built-in tensor expression algorithms
│   ├── nn/                      # public neural network API
│   │   ├── modules/             # stateful Module implementations
│   │   ├── functional/          # stateless tensor functions
│   │   ├── backends/            # cuDNN, and read-only hook-call adaptation
│   │   ├── utils/               # construction helpers such as weight norm
│   │   └── attention.py
│   ├── autograd/                # functional autograd
│   ├── fft/                     # differentiable native FFT namespace
│   ├── linalg/                  # decompositions, solvers, norms and contractions
│   ├── distributions/           # distribution families and shared constraints
│   ├── init/                    # initializer families and shared fan/gain rules
│   ├── ops/                     # tensor, indexing, reduction and shape implementations
│   ├── misc/                    # deprecated same-object facade for the tensor API
│   ├── pool/                    # deprecated same-object facade for the pooling API
│   ├── optim/                   # optimizer facade and algorithm modules
│   ├── sparse/                  # COO sparse tensors and sparse convolution
│   ├── compat/
│   │   ├── torch/               # canonical Torch-style API compatibility
│   │   ├── fsdp2/               # distributed FSDP2 compatibility
│   │   ├── triton/              # Triton API bridge and deployment commands
│   │   ├── shim/                # Torch shim runtime and deployment commands
│   │   ├── module_patcher.py
│   │   └── external_backend.py
│   ├── selftest.py              # post-install smoke test
│   ├── tools/                   # user-facing tools, including benchmarking.py
│   ├── backends/                # package path bridge for a source checkout
│   └── distributed/             # native launch, rendezvous and communication helpers
└── jittor_utils/                # standalone import bridge to jittor/build/utils
```

## Package composition contract

The public NN and tensor domains below are composed from their canonical owners.

## Neural network API

`jittor.nn` is the public package. Stateful layers live in `nn.modules`, stateless operations
in `nn.functional`, and optional accelerated paths in `jittor.backends.cuda.kernels`.
`nn.backends` holds **call adapters, not CUDA implementations**. Public re-exports must point
at the canonical implementation object; that holds only when the wrapper really enforces a real
API contract.

The dependency direction is:

```text
nn.modules -> nn.functional -> Jittor tensor/core operations
nn.backends ----------------> explicit backend/compiler interfaces
```

**A functional module must not import a stateful layer implementation.** Backend adapters must
stay optional and fail with an **actionable capability error** when their toolchain is
unavailable.

## Miscellaneous and pooling APIs

`jittor.ops` owns tensor, shape, indexing and composition operations. The historical
`jittor.misc` import remains a **deprecated same-object facade**, including the old submodule
paths. Public names and pickle global symbols resolve to the canonical implementation; **there
is no second editable math implementation tree under `misc`.**

Pooling mathematics and argument validation live in the ordinary `nn.functional.pooling`
package, split into separate owners for average pooling, 2D/3D cores, adaptive, 1D and
unpooling. `nn.modules.pooling` only keeps constructor arguments and calls these stateless
implementations; **a functional call does not construct a temporary Module**. CPU/CUDA generated
source keeps a single source of truth, and backend emission constructors stop at the existing
registration boundary.

`jittor.pool` and its historical submodules are **deprecated re-exports**.
`nn.modules.pooling_legacy` keeps three historical classes under their original class names:
`AvgPool2d` and `AvgPool3d` keep their forwarding-layer state for old pickles, while
`AdaptiveAvgPool2d` keeps its fixed-window algorithm -- **the latter deliberately differs from
the current NN's overlapping-bin algorithm; a layout move does not silently change its
numerical rule.** The adaptive-window intermediates are function locals, not persistent Module
state.

The sole owner of the historical switch `pool_use_code_op` is
`nn.functional.pooling._state`. `jt.pool`, `jt.nn` and the functional pooling package expose
live reads and writes of **the same value**, including temporary attribute override and
restoration. **Backend execution never reads a copied facade value.** NN constructs its
functional and module owners before loading the legacy facade, so this compatibility import
does not create a bootstrap cycle.

`jittor.sparse` owns coordinate-format sparse tensors and sparse neural-network kernels in
separate submodules. The historical name `jittor.nn.sparse` is a same-object alias of
`jittor.sparse.convolution`; `jittor.nn` and `jittor.nn.functional` re-export those canonical
callables.

`jittor.autograd` owns functional automatic differentiation. `jittor.fft` owns the
differentiable FFT/shift/frequency namespace shared by native Jittor and Torch mode.
Concatenation and indexing are in `jittor.ops`, pooling in `jittor.nn`, the optimized softmax in
`jittor.backends.cuda.kernels.nn`, and weight normalization in `jittor.nn.utils`.
**Historical root-level spellings are import aliases only**, with no physical source file or
wrapper implementation kept.

## Import and initialization rules

Torch's dtype objects and their native/NumPy consumption points follow the [frontend dtype boundary](compatibility/frontend-boundaries.en.md#dtype-boundary).

- A module import **must not** compile kernels, download resources, modify the source checkout,
  or silently install external packages.
- **Registration must be idempotent.** Re-importing a compatibility module must not wrap the same
  callable twice or create a second module object.
- Optional dependencies are checked at the **operation boundary**, unless the import-time
  discovery itself is that API.
- A broad exception handler may annotate and **re-raise** a failure; it **must not** turn a
  half-installed compatibility interface into an apparent success.
- Expensive imports do not enter collection-only structural tests.
- A top-level definition in the same file **must not** be silently replaced by a later
  definition. Identical implementations across files are scanned as well; retained duplicates
  must belong to a narrow, reviewed category, such as an independent deployment entry point,
  backend code-generation templates, model-local architecture blocks, or historical
  serialization readers.

## Refactoring process

Every module move:

1. inventory definitions, assignments, imports, registrations and consumers;
2. explicitly define the canonical destination and any compatibility aliases;
3. move **one coherent domain slice**, carrying no unrelated behavioural changes;
4. compare the definition sets and public exports before and after **mechanically** where
   possible;
5. test import identity, public calls, dynamic dispatch, serialization where applicable, and the
   relevant CPU/accelerator behaviour;
6. delete the transitional source path and add it to the structural gate;
7. update the long-term documentation and active links **in the same change**.

**Two editable implementations must not survive after a move.** Compatibility must delegate to
the canonical object, and must have exit criteria.

## Acceptance

A source-layout change is acceptable when all of the following hold:

- imports and public names keep their documented behaviour;
- no historical implementation tree or root-level compatibility file remains;
- the wheel contains all required runtime resources and excludes repository-only tests/tools;
- `bash tools/check_repo_layout.sh` passes;
- targeted tests, structural tests and every affected backend gate pass;
- any **deliberate incompatibility** is recorded in the release notes.
