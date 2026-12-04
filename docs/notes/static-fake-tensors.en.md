# Static FakeTensor metadata

FakeTensor uses genuine native metadata-only Vars as its backing. Its logical
device can be CPU, meta, or an explicit `npu:N` ordinal; its storage device is
meta. It owns no data buffer and cannot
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

The executed qualification uses static CPU samples; guarded ACL admission is described below. Overlapping input samples, unsupported
layout copying, composed modes, data-dependent scalars/output shapes, symbolic
shapes and unsupported physical placements fail explicitly. The bounded inference AOT
path described below performs its own real graph execution; it cannot inherit
success from the preceding checks.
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

This eager building block itself produces no graph or compiled artifact.
The separate graph compiler below consumes it; this leaf does not perform
FunctionalTensor wrapping or commit caller mutations. `torch.func.functionalize` now explicitly rejects calls
instead of returning the unchanged function as if it were transformed.
The eager leaf alone does not qualify the 23 official RMSNorm AOT cases or
real NPU execution.

## Functionalization of captured CPU FX graphs

`jittor.compat.torch.functionalization.functionalize_graph(graph_module)` lowers
supported mutations in an existing FX graph into executable SSA tensor
expressions. Basic slices, contiguous reshapes, transposes and permutations
retain their logical alias roots. Writes rebuild those roots using out-of-place
arithmetic and the public expression-valued `jittor.setitem`; subsequent reads
and returned views resolve against the current root, while earlier computed
values keep their earlier versions. Mutable custom operators lower through the
schema-qualified `auto_functionalized` higher-order operation.

The result is a genuine new `GraphModule` returning `(outputs, updated_inputs)`;
`mutated_input_indices` identifies the updated inputs. It leaves caller inputs
unchanged, and returned views can alias a returned updated root. It does not
implement `torch.func.functionalize` input copy-back or `remove='mutations_and_views'`.
The compiled Python graph executes without re-entering the original function or
calling its ordinary in-place methods. It is a tensor graph, not CPU device
capture or a compiled machine-code artifact.

External input storage aliases, unsupported node effects, undeclared `out=` writes,
metadata changes, symbolic view parameters, arbitrary indexing, noncontiguous
reshape, autograd, subclasses, meta/empty tensors and unsupported physical placements are refused.
The supported graph may be reused for compatible concrete shapes and new data;
this graph pass has no symbolic shape solver or arbitrary Python tracer.
Schema-declared custom `out` arguments use the same explicit mutation lowering.

## Bounded inference operator AOT

`jittor.compat.torch.aot_inference.compile_operator` captures one registered
opaque mutable custom-operator dispatch into a real FX `GraphModule`, lowers it
with the functionalization pass, and executes that fixed graph on subsequent
inputs. Capture executes no numeric kernel and retains no example Tensor. The
opaque kernel executes once per graph call, through the higher-order operation;
it is not traced or replaced with a numerical reference. Schema positional
arguments remain positional even when the Python kernel uses different names;
keyword-only arguments retain their schema names.

For `dynamic=True`, positive extents are runtime dimensions, while rank, dtype
and scalar/optional arguments are guarded. The opaque operator owns its
inter-dimension constraints. The graph may execute new compatible shapes and
values without recapture; this is not a general SymInt constraint solver. The
static variant additionally guards exact shape and strides. After validating
all mutation metadata, a directed public `jittor.sync` evaluates all graph
results and updates before any input copy-back. This preserves pre-write reads
of lazy expressions without a global synchronization or host data transfer.

Both AOT opcheck selectors execute this compiler, independently validate fake
metadata, and compare actual eager and graph returns plus all post-mutation
arguments. A void result cannot pass by comparing `None` alone. Corrupt graphs,
missing copy-back and wrong fake metadata fail. Training, unsupported physical placements,
external storage aliases, data-dependent output shapes, random effects, lists,
multiple returns and unsupported dispatch modes remain explicit errors.
`torch.func.functionalize` remains unsupported. CPU graph execution does not
qualify accelerator execution or the complete official RMSNorm test matrix.

Recognizable explicit graph defaults are rejected because the underlying FX
code generator does not support defaulted signatures. The existing placeholder
API cannot distinguish an explicit `None` default from no default; that legacy
signature gap remains unsupported. Node type and metadata are retained. The
operator compiler binds all schema defaults before capture, including `None`.

Custom fake returns are validated at the dispatcher schema boundary: void
requires `None`, a single Tensor cannot be wrapped in a list/tuple, and multiple
returns accept list/tuple with matching arity and element types, normalized to
a tuple. Fake metadata checks do not compare scalar data values.

## Explicit logical NPU metadata

Factories inside `FakeTensorMode` and `mode.empty_strided` accept explicit
nonnegative `npu:N` metadata without asking for a current device or initializing
a backend. Backing remains a genuine native Meta Var (`_is_meta`,
`location() == "meta"`, zero pointer), even though the public logical device is
`npu:N`. The metadata storage binds its logical type and ordinal: views retain
that identity, clones obtain independent storage, and aliases cannot be
relabelled onto another ordinal. Mixed logical-device operations are refused.

Bare `npu`, CUDA/other accelerator labels, device migration, and reading fake
data remain unsupported. An ordinal is metadata, not evidence that a physical
device exists. Logical metadata alone does not authorize real ACL execution. The physical
admission below is separate; logical-device Host tests exercise genuine Meta storage only. Native's
Meta-backing/logical-device separation informs the mechanism; Native NPU
execution and the official ACL tests have not been run here.

This bounded custom-op provider requires one common logical input device even
when a schema contains an argument called `device`. Cross-device custom fake
kernels that Native Torch may support remain `NotImplementedError` here. Only
owned allocation factories may explicitly choose a new logical output device.


## Native physical placement admission

Real conversion and bounded inference lowering retain the CPU path and include
an ACL admission branch. It reads native Var descriptors for Meta state,
placement backend, ordinal and allocation location rather than overridable
Python attributes. ACL requires explicit backend 2, a matching nonnegative
logical `npu:N` ordinal, an already loaded source-current ACL Core and its
registered backend. No device enumeration or SDK initialization is requested.
A lazy allocation may materialize through the owned public pointer method;
host/disk parked storage, runtime-following placement and custom ACL subtypes
are refused. Fake construction verifies native Meta backing before and after
subclass creation.

Storage identities include backend and ordinal. Inputs, writable clones,
updates and returned Tensors must share a physical device; captured artifacts
bind that identity through execution. Updates are checked after the joint
directed synchronization and before copy-back. Physical conversion is checked
before memo lookup. Logical NPU Fake `is_cuda` is true to match this frontend's
existing accelerator API classification; `device` remains `npu:N` and backing
remains Meta. `get_device()` returns the explicit ordinal, or -1 for CPU/meta.
These properties neither enable CUDA nor establish actual device residency.

CPU execution and genuine Meta/refusal tests cover this branch's Host contract.
Actual ACL execution is NOT_RUN: it requires a reviewed, matching Framework/Core
cohort and real device validation. The new admission checks do not establish
SDK physical mapping, accelerator kernel coverage or official RMSNorm passage.


## Independent strided allocation

`torch.empty_strided` and `Tensor.new_empty_strided` allocate independent real
storage for nonoverlapping layouts expressible through basic slices and
permutations with divisible positive strides. Requested shape, stride and zero
offset are checked; the rectangular backing can include trailing padding beyond
Native's minimal storage span. No data copy or gather substitutes for a view.
The method inherits its receiver's dtype/device, independently of the global
default device; `requires_grad` defaults to false and explicit true creates a
leaf. Meta layouts use `meta_strided_view` without bytes. Real overlapping,
zero-stride, nonrepresentable and noncanonical empty layouts, pinned memory and
non-strided layouts explicitly fail. Native supports some of these rejected
layouts; this is a bounded allocation contract, not general `as_strided`.
