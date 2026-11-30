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
