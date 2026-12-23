# ACL backend contracts

[Section contents](../index.en.md) · [中文](acl-backend-contracts.md)

- Status: Accepted. Host-only contracts are implemented and gated; device
  acceptance on Ascend 910B3/CANN is a separate, still-required gate.
- Owner: ACL backend maintainers
- Recheck when: a runner stops using `BaseOpRunner::launch`, an attribute schema
  changes, a descriptor cache is attached to a runner, or `BackendOps` changes ABI

This page is the developer contract for the ACL (Ascend/CANN) backend: how
runners launch, how operator attributes travel from Python to C++, what the
descriptor cache shell guarantees, and what counts as device evidence. Build
layout, registration and the `jt.code(..., backend="acl")` source rule are in
[Operator dispatch](../runtime/operator-dispatch.en.md) ("ACL kernel registration" and
"Backend fallback policy"); installation and day-to-day use are in the
[Ascend 910B guide](../../guides/hardware/ascend-910b.en.md).

## What host-only evidence proves

Code organization may proceed without the hardware. Host-only evidence (stub
SDK syntax checks, CPU-only decoder probes, static source contracts) can
establish a code boundary, but must not be reported as NPU validation. Real
Ascend 910B3/CANN acceptance remains a separate device gate, and every such run
must prove no CPU fallback.

## Shared launcher migration is closed for the standard owners

The standard ACL workspace/query/execute tail is centralized in
`BaseOpRunner::launch` (`backends/acl/kernels/native/base_op_acl.cc`). The last
standard owners that drove the aclnn execute call themselves --
SWhere, Sigmoid backward, BatchNorm forward and BatchNorm backward -- go through
it, each keeping its synchronous execution policy; BatchNorm backward still frees its output
mask after the launch has synchronised. A failed `aclnn` execute therefore
raises with the operator name and the decoded ACL status instead of printing a
line and leaving the output undefined while the graph continues.

The closing census was "all 71 `executeOp` owners are tail-free"; owners added
since then are written against `launch` directly, and the survey in
`tests/_helpers/acl_launch_tails.py` still finds no hand-rolled tail (it now
counts 91 owners). Reduce prod's three paths -- whole tensor, one axis, and a
staged multi-axis reduction over intermediate tensors -- each call `launch`, the
staged one asynchronously so its unconditional barrier still lands before the
intermediates are freed. Two owners keep a `syncRun()` of their own for a reason
the shared tail cannot express: the AdamW loop synchronises once after its last
step rather than once per tensor, and the staged product path synchronises after
freeing its intermediates. KVCacheMemcpy never had a tail; it is a per-token
`aclrtMemcpyAsync` path with no aclnn workspace executor, and it is outside the
attribute and descriptor contracts below.

The same conversion closed silent failures: a failed product used to return the
untouched output buffer as the reduction, and a failed `aclnnMaxDim`/
`aclnnMinDim` workspace query left both values and indices uninitialised. Both
raise now. The invariant (no family issues its own execute call, allocates its
own workspace, or handles its own query failure) is asserted by
`tests/structure/backends/acl/test_acl_launcher_contract.py` and
`test_acl_runner_failure_contract.py`, not by a site count.
`tools/build/acl_launch_program.py <old-tree> <new-tree>` reduces every owner
to its (workspace query, execute entry, sync policy) token stream, so a
launcher refactor can be shown to change no device-visible sequence.

Validate on an Ascend 910B3 after sourcing CANN and confirming the device:

Check the device with `npu-smi info` and run `tests/backends/acl/test_acl.py` and `test_aclop.py` with scheduler-assigned devices, synchronous diagnostics and `backend_fallback=error`.

The run counts only if the owners actually executed on the NPU with
independent result/gradient checks. Each owner must synchronize inside
`forbid_backend_fallbacks()` and record a zero `backend_fallback_count()` delta.
Fallback attempts are NOT NPU validation, even if the request was rejected and
caught by the test. Keep the `execute launcher failed` and
`aclrtSynchronizeStream failed` diagnostics for failure attribution; log matching
is not the fallback acceptance gate. Repeat with `sync_run=0` to confirm the
asynchronous path still launches on ACL under the same checks. Hosts without
CANN and an Ascend device must not report hardware validation for launcher
changes.

## Syntax-checking ACL sources without CANN

A host without CANN can still parse the ACL translation units against a
generated stub SDK; see [jittor-ascend-acl](https://github.com/JittorEcosystem/jittor-dev-skills/blob/main/skills/jittor-ascend-acl/SKILL.md). That check catches
parse errors, unknown identifiers, and a workspace query passed where a launcher
belongs. It cannot check the arguments of an `aclnnXxxGetWorkspaceSize` call,
because those signatures are not knowable without the SDK.
It is not hardware validation.

## Structure boundaries

- `AclOpFunctions` type erasure is implemented: one uniform query callback and
  one checked execute pointer replace the signature-specific slots
  (`backends/acl/include/acl_op_registry.h`). The grouped unary/cast/binary/add
  query families keep their argument adaptation; other runners keep their typed
  direct queries. One immutable registry in `backends/acl/src/acl_jittor.cc` is
  shared across translation units, and all consumers and preflight signature
  checks use it.
- Attribute data plumbing is connected for the attribute owners: Softmax and
  its backward, Triu, Flip, Cumsum, Gather and Scatter as well as the
  convolution, normalization, pooling, indexing, attention and matmul families
  declare a schema in `acl_code_attributes.h`, and their Python builders send
  values through `_code.py` instead of interpolating them into generated
  source. The data-channel contract is below.
- Descriptor caching remains a host-only shell. No runner caches `aclTensor`
  descriptors yet; ownership and invalidation must be wired before any
  shape-keyed cache is attached, and descriptors must not be cached by shape
  while addresses remain mutable.

An attribute owner migrates together with its Python caller, forward/backward
attribute construction, wire schema and key contract. Changing only a generated
assignment leaves an incomplete boundary.

## Atomic attribute migration gate

| Field | Required invariant | Static evidence |
| --- | --- | --- |
| `schema_version`/`op` | version and registered owner are validated before decode | decoder rejects an unknown version or owner |
| scalar/vector value | type tag, required/default rule and canonical vector order are preserved | schema contract covers valid and malformed records |
| generated `OpAttr` | C++ receives decoded values without parsing generated source text | no attribute string interpolation for the owner |
| JIT/cache key | compiled code identifies owner/schema and tensor signature; attribute identity uses sorted typed values and the schema version | different attributes share source but keep distinct data; canonical keys exclude pointer/object identity |
| failure path | malformed data raises `UserError`; internal schema mismatch raises `InternalInvariantError` | negative cases are asserted before any ACL call |

The JIT source contains a fixed decoder call, not interpolated attribute values.
CodeOp owns the data map for each invocation. The decoded canonical key is not
the compiled kernel key: changing a runtime dimension does not recompile the
decoder. `apply_acl_code_attributes` memoizes decoding per distinct payload in a
bounded thread-local table, so a payload that changes every execution (a seeded
dropout) cannot grow it without limit. Descriptor caching and registry changes
stay separate atomic changes from an attribute slice so each can be reviewed and
rolled back on its own.

## Data-channel schema and decoder

The wire schema is a versioned, operator-scoped map:

- `schema_version`: integer, currently `1`, required;
- `op`: immutable string matching the registered ACL owner, required;
- scalar fields: typed `int64`, `float64`, or `bool`; absent fields use the
  operator's documented default, never an implicit zero;
- vector fields: typed homogeneous `int64[]`/`float64[]`/`bool[]`; absent vectors
  use an explicit empty/default value;
- `cache_key`: sorted `(field_name, type_tag, value)` tuples plus schema version;
  pointer addresses and Python object ids are forbidden.

Non-finite floating-point values are rejected. The C++ key serializer always
uses `std::locale::classic()`, so a host with a comma decimal separator
serializes the same float as one with a period, and keys stay stable when a
graph is prepared on one host and executed on another.

The shared C++ decoder boundary is `backends/acl/include/aclops/acl_data_channel.h`.
The production adapter `acl_code_attributes.h` is a consumer; the decoder
validates the
operator name, schema version, type tag, and required fields before an owner
constructs an `OpAttr`. The header has no
ACL/CANN include and can be compiled on a CPU-only host. Its CodeOp wire bridge
is `acl_code_data.h`; attribute classes and runner assignment stay in the
CANN-aware adapter.

`AclDecodedData decode_acl_data` takes `const AclDataRecord& record`, an expected operator name and an attribute schema. It returns decoded fields and writes `canonical_cache_key`.

The Python half is `backends/acl/kernels/ops/acl_data.py`, with no CANN
dependency. `validate_acl_data()` applies schema defaults, rejects unknown or
wrongly typed fields and emits an address-independent `canonical_cache_key`.
`encode_code_data()` sends the record through the existing string-to-double
DataMap: signed int64 values use two exact uint32 lanes, so values beyond 2^53
are not rounded. Unknown keys within the reserved prefix are rejected; other
CodeOp data is untouched.

`AclDataOwner` holds an immutable operator name and schema copy and exposes
`op()`, `schema()`, `decode(record, canonical_cache_key)` and
`consume(record, canonical_cache_key, consumer)`. Constructing an owner
validates its schema (including an invalid type tag on a field without a
default) and rejects an empty operator as `InternalInvariantError`, so a bad
registry declaration is never misclassified as caller data. Malformed user data
-- an unknown field, wrong type, missing required value, a
non-canonical vector representation, or an unsupported schema version -- raises
`UserError` before any ACL call.

`consume()` passes the callback an `AclDataView`: a borrowed, non-copyable and
non-movable view with typed accessors (`int64`, `float64`, `boolean` and the
three vector forms), `has(name)`, and the validated metadata. A consumer asking
for a wrong type or an absent field gets `InternalInvariantError`. The view is
valid only during the callback: a launcher copies values into its own attribute
object and must not retain the view. `AclAttrRunnerContract` adds a fixed
`AclAttrBinding` list on top; construction rejects duplicate, undeclared or
type-incompatible bindings, and its view rejects fields outside the bindings.

## Descriptor identity and cache shell

An attribute key alone is not a descriptor identity. The descriptor key also
contains the complete shape (an empty shape is the valid zero-dimensional case),
dtype, layout and device; strings are length-prefixed under a fixed key version,
and negative dimensions, empty metadata, pointer values and Python object ids
are rejected before lookup. A descriptor prepared for another device, layout or
shape cannot be reused because operator and attributes match.

`AclDescriptorKey`, `canonical_descriptor_key()` and `make_descriptor_key()`
implement this in `acl_data_channel.h`; `descriptor_cache_key()` and
`DescriptorCache` mirror it in `acl_data.py`, validating the full key before
every mutating or lookup entry point. `AclDescriptorCache<T>` is a lifecycle
shell: the caller supplies the value and a builder, and the shell never creates,
aliases or retains a raw `aclTensor`. Both halves provide:

- build-once `get_or_create`, and `acquire(key)` leases on existing entries;
- `is_current(handle)`/`get(handle)`, which fail closed with an internal error
  on a stale or malformed lease, and `release(handle)`, a no-op (`false`) for a
  stale lease, so a delayed callback cannot erase a rebuilt equivalent entry;
- `erase(key)` before an owner releases or replaces a device allocation (a
  per-key tombstone epoch keeps older leases stale even if the same key is
  rebuilt), `erase_device(device)` for allocator/context teardown (advances that
  device's generation even when it has no entries), and `clear()` for global
  teardown;
- `device_size(device)`, a read-only teardown diagnostic counting live entries
  of one device.

Generations are lifecycle bookkeeping and are absent from the canonical key, so
an equivalent descriptor rebuilt after teardown has the same identity while old
handles stay detectably stale. A future CANN runner may replace the value with
an RAII `aclTensor` owner; it must release that value before invalidating the
key and keep the schema checks, key fields, generation invalidation and the
user/internal error split.

## Migration order

1. **Implemented:** data-channel schema, CodeOp wire encoding and C++ decoder.
2. **Implemented:** attribute owners consume runtime attributes through the
   channel, forward and backward together.
3. **Host-only prerequisite defined:** descriptor identity and the cache shell
   above. Next: device-side address rebinding and invalidation, then attaching
   the shell to a real ACL runner. A shape cache must never reuse a descriptor
   with a stale address.
4. **Implemented:** `AclOpFunctions` erased query plus checked execute ABI, one
   immutable registry, typed runner arguments and the synchronous/asynchronous
   launch policies preserved.

## Host-only gates

```bash
JITTOR_TORCH_SHIM=1 PYTHONPATH=python python -m pytest -q tests/structure/backends/acl
```

`test_acl_data_channel_contract.py` compiles and executes a consumer probe on a
CPU-only host (defaults, vector order, cache-key identity, wrong-type failure,
binding whitelist and registration failures). Passing these is not evidence
that an Ascend device executed anything.

## Device acceptance

Run on an Ascend 910B3 after sourcing CANN:

Check `npu-smi info` first, then run `tests/backends/acl/test_acl.py` on the NPU.

A run is accepted only when the intended ACL operator executes, independent
values/gradients and residency pass, the native `backend_fallback_count()` delta
is zero, and `npu-smi info` confirms the target card. The `tests/backends/acl`
autouse fixture applies `forbid_backend_fallbacks()` when Jittor is already
loaded; each test must synchronize or fetch inside that scope. Standalone probes
and tests outside that directory import the scope explicitly:

```python
import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks

if not jt.compiler.has_acl:
    print("ACL unavailable")
else:
    jt.flags.use_acl = 1
    with forbid_backend_fallbacks():
        y = jt.ones((2, 3)) + 1
        jt.sync_all(True)
        assert y.sum().item() == 12
        print(y.device)
```

`run_owner()` is the operation under validation; construct its device inputs
inside the scope too. The scope performs no implicit synchronization.
`jt.runtime.backend_fallback` accepts `error`, `warn` and `allow`; only `error`
is an acceptance policy. The counter includes rejected attempts, so catching an
unsupported-operation exception does not make a test pass. Only
preflight unsupported decisions may request fallback; execution exceptions propagate after
cleanup and must not retry on CPU. `warn` and `allow` are explicit
debugging policies. SDK/launcher logs remain useful for failure attribution, but the
absence of a fallback log line is not evidence of no CPU fallback.

For an attribute owner, also run its exact node, for example:

Select the softmax and triu tests in `tests/backends/acl/test_aclop.py` and check how many actually ran.

Record the card model, CANN version, selected node, device residency and the
zero fallback-attempt delta with the result (see
[NPU validation templates](../testing/npu-validation-templates.en.md)). A host-only or static
pass never closes device acceptance.


## Explicit operator-workspace observation and release

`jt.core.acl_workspace_info(device)` snapshots the existing ACL scratch owner for
one logical device under the executor lock. It does not flush a graph, initialize
ACL, allocate a workspace, or read tensor payloads. The detached record reports
current bytes/address, allocator name/address/device/kind, allocation ID, stream,
global retired-workspace count/bytes, and the number of live device graphs. The
current workspace is not a Var: allocator-used bytes can include it even when a
Var graph dump has no corresponding node. Pointer values do not establish physical
residency, ownership of another allocation, or allocator peak usage.

`jt.core.acl_release_workspace(device)` is an explicit execution boundary, separate
from ordinary synchronization and garbage collection. It rejects any in-progress
capture or live executable device graph before flushing, drains pending execution
with a strong synchronization, takes the executor lock, checks the graph guard
again, and requires the requested logical device to be current. It then waits on
the scratch owner's recorded stream and frees only that scratch block through the
same allocator and allocation ID. Parameters, gradients, optimizer state, and
execution policy are not changed. The next operator can allocate a workspace
again. No workspace is automatically discarded by every synchronization call.

Both APIs require an ACL build; unsupported builds raise rather than fabricating
empty accelerator statistics. The host lifecycle test compiles the actual scratch
owner and public boundaries against fake ACL/allocator services. It is not NPU
qualification. Real-device qualification must observe workspace growth, query and
release, prove live tensor values/owners unchanged, rerun the original operator
with independent numerical checks, and verify that release rejects a live capture.
A lower pool counter alone does not prove that card-wide free memory increased.


## Public NPU stream/event implementation: first source stage

This is a source contract, pending build and real device acceptance. It does
not extend any historical component, model or complete-scene qualification.
The canonical Torch owner is `compat/torch/installers/npu_streams.py`; the
installer publishes the same class objects in `torch.npu` and
`torch.npu.streams`. It does not reuse the CUDA logical stream implementation.

Core owns real ACL streams, borrowed default streams and device-lazy events.
Native handles are observations, not caller-supplied capabilities. Each public
object retains its Core resource owner, and a recorded event/wait retains the
actual native resources it depends on. Stream selection submits the pending
lazy graph under the previous selection before publishing the next selection.
Both ACL kernel launch and the compute/copy gateways use the selected native
stream. A stream context restores the source and destination device selections
on normal and exceptional exit.

The admitted first subset requires `async_execution=0`, one public calling
thread and the sharing SFRL allocator with NFEF disabled. An unsupported
configuration raises; no flag is changed to obtain admission. Only priority
zero, nonblocking/non-IPC events, same-device waits and timing are implemented.
Graph capture/replay on a selected public stream is rejected. Priority reading
raises an unsupported error, as genuine Native did; no priority value is
invented. Unrecorded event query/wait follows the observed true/None contract.
Recorded queries call CANN and distinguish its reversed stream/event enum
encodings; driver errors and unknown statuses raise.

`record_stream` registers a genuine stream lease against the allocation owner,
including every view/share. The last owner release records actual completion
events. The exact underlying allocator/pointer/span/token stays held until
all those events query complete. It therefore also protects work submitted
after registration. Allocator policy pools are separated by selected stream,
preventing one stream from reusing another stream's cached blocks. Collection
can release only genuinely unused storage; it does not guess completion.

BackendOps ABI 6 appends optional native stream/event query callbacks and
preserves ABI 5's `copy_strided_from_dense` member. All backend providers and
Core DSOs must be rebuilt together. A backend without query callbacks remains
registrable; public ACL queries explicitly reject missing callbacks.

The public per-device memory functions read the real Jittor pool counters and
peaks. Their fidelity remains approximate relative to PyTorch's allocator:
multiple stream pools retain their own peaks. `memory_stats` exports only the
counters Core records and does not fabricate a stream-synchronization count.
Device properties expose only the actual CANN name and driver total memory.
Cached-memory aliases delegate to the same native reservation/reset owners.

The generic NPU regression source covers nested/exception/cross-device restore,
real producer/event/wait/consumer values, timing, view lifetime including work
after registration, per-device memory and explicit parameter refusals. Host
owner/status fixtures and syntax checks are separate from actual NPU evidence.
The timing-event change to `aclrtCreateEventExWithFlag(TIME_LINE)` specifically
requires a CANN 8.5 timing and repeated-record device gate.

DeepSpeed admission remains separate. This stage does not implement
`initial_seed`, `default_generators`, `_lazy_call(callback)` or the seven NPU
typed Tensor constructors. No seed, callback effect, tensor result or complete
ZeRO/engine support is claimed for those still-pending consumers.


## Public NPU initialization, global RNG and typed constructors

BackendOps ABI 7 appends optional native initialize and passive initialization_state
callbacks after the ABI 6 queries. Rebuild every backend table and related binary.
The ABI 5 copy_strided and ABI 6 stream/event query fields keep their semantics.
Only ACL supplies this lifecycle owner; null callbacks on other backends mean
unsupported, never a build-flag prediction of readiness.

The sole ACL initialize_locked publishes its real PID only after aclInit, device
discovery and initial selection succeed. Shutdown withdraws readiness. Its passive
snapshot performs no driver call, mutex acquisition or initialization. The canonical
Python facade must also have completed deferred callbacks in this PID before
torch.npu.is_initialized returns true; native readiness alone is insufficient.

First Python initialization currently requires async_execution=0. Async1 is refused
without changing the flag. The safe chain is Python facade/explicit NPU factory ->
original async_exec_wait -> ExecutorEntryScope -> Python initialization lock ->
native initialization -> global Generator publication -> FIFO callbacks -> Python
complete -> native frontend-complete PID. Normal successful initialization executes
once. On a callback error the complete queue is retained, the original error remains
its cause and initialized stays false. A retry replays the queue from its first
callback, including previous successes. Callback reentry into lazy_init returns;
actual NPU work from that same initialization thread is permitted.

Actual ACL allocation, copy, compute-stream and stream/event creation/submission
gateways check pending frontend initialization. Discovery alone never drains it.
A first native worker call without a GIL, or first direct Core work already inside
the executor, is explicitly refused before device work while keeping it pending.
Initialize torch.npu at a safe Python boundary first. No arbitrary C++ worker
acquires a GIL or runs Python halfway through an execution graph. Scheduling flags
are never changed and callbacks are not discarded. Native Jittor without an
installed Torch facade has no Python callback queue and keeps its original path.

default_generators starts as (). After real native initialization and before the
callbacks it publishes stable per-device ACL global-state views of the canonical
Generator class. initial_seed reads rng_initial_seed; seeding and state restoration
use the original ACL RNG owner. Jittor owns the random algorithm and state format;
neither PyTorch random-sequence parity nor native RNG-state byte identity is claimed.
Private torch.Generator('npu') and pickling global ACL views remain explicitly
unsupported; CUDA generator handles are not used as substitutes.

Seven canonical npu_types legacy constructors use the shared actual typed factory
with explicit NPU placement while retaining existing CPU/CUDA default paths.
Positional arguments are accepted; keywords are currently refused. Unsupported
device/dtype operations retain their real runtime error without host fallback or
precision reduction. This source grants no device, two-rank HCCL, DeepSpeed Zero2
or model support. Separate matched Native/Candidate gates must cover failed-init
retry, actual callback work, per-device RNG and typed values.
