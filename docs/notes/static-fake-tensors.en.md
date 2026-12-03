# Static CPU FakeTensor

FakeTensor uses genuine native metadata-only Vars as its backing. Its logical
device is CPU and its storage device is meta. It owns no data buffer and cannot
read, migrate, or execute that storage. `FakeTensorMode.from_tensor(...,
static_shapes=True)` memoizes object conversion and preserves storage aliases,
shape, strides, storage offset, dtype, and requires-grad metadata. Native
`meta_strided_view` retains source lifetime through graph edges and validates
bounds and integer overflow.

The mode dispatches to registered fake/Meta kernels and refuses real CPU kernels.
For non-builtin custom operators with a mutable Tensor argument and no returns,
it follows PyTorch's generic void inference: model data mutation without running
a numerical kernel or replacing real execution. Immutable or returning operators
need a real fake implementation. Mode exit and exceptions restore thread-local state.

`torch.library.opcheck(..., test_utils="test_faketensor")` executes independent
fake and real CPU paths. It compares output shape, dtype, logical device,
requires-grad, offset, and significant strides, plus three aggregate alias
predicates: output/input storage aliases, returned input objects, and aliases
among outputs. Real copies protect the caller's samples. Numerical comparisons
do not substitute for this check; schema mutation checks run separately.

The current scope is static CPU samples. Overlapping input samples, unsupported
layout copying, composed modes, data-dependent scalars/output shapes, symbolic
shapes, accelerator simulation, functionalization, and AOT fail explicitly.
`test_aot_dispatch_dynamic` cannot inherit success from the preceding checks.
This capability does not prove real NPU execution, complete official RMSNorm
nodes, or a complete Support workflow.

Custom autograd wrapping with differentiable inputs, reflected arithmetic, memory-format migration and inplace-view checks explicitly fail in this static scope. Registered operations and supported forward arithmetic recover the real FakeTensor owner outside a mode; internal metadata kernels have a separate re-entry guard.

## Eager custom-operator mutation lowering

`torch._higher_order_ops.auto_functionalize.auto_functionalized(op, **kwargs)`
now has a bounded real CPU eager implementation. It clones declared writable
Tensors in schema order, preserving supported shape, strides, storage offset,
dtype and device, executes the registered operator exactly once, and returns
its outputs followed by the updated writable arguments. A void operator places
`None` first. Inputs are not committed back; read-only argument identities are
preserved. Kernels must honor their declared schemas: the separate `test_schema`
check, rather than this lowering, detects undeclared mutation.

The scope is ordinary static, nonempty CPU Tensors without autograd, including
nonoverlapping padded/permuted layouts expressible as real slices, reshapes and
permutations. Optional writable `None` arguments remain `None`. Shared storage
involving writable inputs, overlapping/unknown layouts, Tensor lists, symbolic
shapes, Tensor subclasses, autograd, FakeTensor/proxy/dispatch modes and selective
reinplacing are explicitly refused. Outputs must not alias any input or other
output, and kernels must not change writable input metadata.

This is an eager building block for future functionalization: no graph or
compiled artifact is produced, and FunctionalTensor, mutation commit and dynamic
AOT remain unsupported. `torch.func.functionalize` now explicitly rejects calls
instead of returning the unchanged function as if it were transformed.
`test_aot_dispatch_dynamic` and `test_aot_dispatch_static` still fail. This stage
does not qualify the 23 official RMSNorm AOT cases or real NPU execution.
