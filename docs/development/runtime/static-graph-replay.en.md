# Static graph replay and training-step capture

[Section contents](../index.en.md) · [中文](static-graph-replay.md)

- Status: implemented (`35cedb1a3` inference graph replay, `2f794e289` training step capture)
- Last reviewed: 2026-11-13
- Owner: Jittor runtime maintainers
- Basis: [the 2026-09-14 parity report](https://github.com/Jittor/jittor/blob/866d5d3e721e9f1d101742b8fe4f97106651491e/docs/results/2026-09-14-jittor-vs-pytorch.en.md),
  [the 2026-09-24 real-model parity run](https://github.com/Jittor/jittor/blob/866d5d3e721e9f1d101742b8fe4f97106651491e/docs/results/2026-09-24-torch-compat-real-models.en.md)
- Recheck when: the capture guards, the automatic-policy thresholds, or the replay counters in
  `jt.profile` change

This page explains when to use inference replay or training-step capture, which changes invalidate a capture, and how to compare results. Read [native runtime](native-runtime.en.md) for submission and lifetime rules. The measurements below are historical evidence, not a guarantee for a new model.

## What exists now

Two entry points, both "capture once, replay afterwards"; the difference is whether what was
captured updates state:

| Entry point | What it captures | Implementation |
| --- | --- | --- |
| `jt.graph_replay(module, *example_inputs)` | one **inference** call: the module is a function of inputs and parameters, and the call leaves nothing behind | [`python/jittor/_runtime/graph_replay.py`](https://github.com/Jittor/jittor/blob/2.0-refactor/python/jittor/_runtime/graph_replay.py) |
| `jt.capture_step(fn)` | one whole **training** step: forward, backward and the optimizer update, together with the parameters, momentum and normalization statistics it rewrites | [`python/jittor/_runtime/step_capture.py`](https://github.com/Jittor/jittor/blob/2.0-refactor/python/jittor/_runtime/step_capture.py) |

The Torch frontend wires `torch.compile(..., mode="reduce-overhead")` to these two: a wrapped
module goes through inference replay, a wrapped function through step capture.

What a captured or replayed `jt.capture_step` call returns is copied out of the recorded step:
it has no autograd edge to this call's inputs or to the step's parameters, and the backward
belongs inside the step function. When an input or a parameter asks for a gradient (outside
`jt.no_grad()`), a gradient outside the step (`jt.grad`, an optimizer's `step(loss)`) that
would flow through such a result into the step raises instead of dropping that part -- also
when the target has another path, as in `step(x) + x.sum()`; the result of the first, eager
call stays differentiable. A gradient that does not reach the step is untouched: to a target
the step does not read, to the result itself, or through a `stop_grad` result. When nothing
asks for a gradient the result is a constant and feeds a trainable downstream module as usual.

There is also an **on-by-default** automatic policy (`JT_AUTO_GRAPH_REPLAY=1`): it looks only
at the outermost module call under `no_grad`, steps in only after the same shape appears twice
in a row, accepts only calls whose input Vars total less than `auto_graph_replay_bytes`
(4 MB by default), and records a device graph only while the working set stays within
`auto_graph_replay_retain_bytes` (256 MB by default). **Input size is the cheap criterion
separating "graph construction saved by replay" from "extra input/output copies"**: measured,
an mlp with 1 MB inputs goes 0.14 -> 0.05 ms, batch-1 ResNet-50 (0.6 MB) 5.9 -> 0.7 ms, and
one SD1.5 denoising step (0.3 MB) 42 -> 20 ms, all worth entering; an 8 MB input,
device-bound mlp (0.49 -> 0.52 ms) is not. Everything else executes as usual.

The recording cap bounds **the extra working set of each device recording**, not the process's
total device memory; weights, other modules or caches of other signatures are outside this
per-recording budget; private fixed input and return buffers also add to the actual resident
cost. `0` means unlimited, and an explicit `jt.graph_replay` is not subject to the automatic
budget either. When the budget is changed through
`jt.flag_scope(auto_graph_replay_retain_bytes=...)`, the next automatic-policy-eligible
`no_grad` call releases that module's existing ordinary captures and stateful-object captures
and re-captures under the new budget; calling again after leaving the scope re-captures under
the restored budget as well. Exceeding the budget only refuses device recording; replay through
the executor and its memory-reclamation mechanism remains available, and calls that leave
`no_grad` keep building an ordinary differentiable forward.

Replay reconstructs returned containers around fresh tensor results. In addition to standard
containers, it accepts plain Python objects whose state is entirely in their attribute dictionary,
and nodes registered with the active Torch pytree registry. A registration must express every
tensor as a child and keep context independent of tensor values. Flattening and rebuilding must
be pure structural operations. Cyclic outputs and objects with opaque state require eager execution.

## Guards: when a capture is invalidated, and when it is forbidden outright

A captured graph is **a snapshot of one set of shapes, one set of parameters and one Python
path**, and on its own it cannot tell that any of them changed. Every call therefore checks,
discards and re-captures once a condition no longer holds, rather than answering with a stale
result:

- the shape, dtype and count of the parameters;
- whether the module is still in the same training mode;
- whether any parameter was rebound (optimizer update, load, device migration) -- the graph
  reads the parameter Vars it captured, an update replaces them, and otherwise it would
  **quietly answer with the old weights**;
- whether the captured graph has not been finished yet. **This is the most important one**: a
  finished graph does not raise; it keeps answering with the values computed last time.

Exact automatic replay refuses random draws. Explicit CUDA step capture uses live
Philox seeds and counters for supported draws, including dropout: each replay draws fresh
values, but its RNG stream need not equal eager execution. Unsupported random operations
prevent device recording. Reading values back to the host during capture also prevents
replay: subsequent Python control flow can depend on those values. Training-step capture additionally
requires the Python-side accounting to declare itself -- `live_array()` (a small array refilled
before every replay, such as fused AdamW's step and learning rate), `on_replay()` (a hook run
before every replay), `guard()` (re-capture when a read value changed), `refuse()` (say
plainly that this step cannot be replayed). Device recording also checks before every launch
whether a leaf has moved (`graph_leaves_moved`).

`replay.stats` / `step.stats` report what actually happened -- how many times it replayed, how
many times it fell back, and why. `prof.replay` in `jt.profile` reads the same counters (see
[profiling and memory](../../performance/profiling.en.md)). **A silent fallback is worse than no
replay**, so these counters are part of the conclusion, not optional debugging output.


Multiple captured steps may share parameters and optimizer state. Each capture owns its
kept graph: a new write must preserve current pending readers without scheduling an older
capture's training step. At capture completion, pending detached outputs and post-update
readouts consume already executed kept values; they must not execute the optimizer twice.
These temporary execution boundaries do not change graph lifetime or finished flags.

Physical views refreshed by a root storage rebind belong to the same state. If the
root has a valid capture record, commit and write back the root only, letting it
refresh its views. Restoring those views as independent state would write through
the root again; later replays could overwrite fresh data with an old view snapshot.
Logical views and views without a valid root record retain their own state records.

During a no-grad captured step, indexed CUDA FP32 and BF16 stores can update materialized
root storage directly. This path accepts equally sized paired 1-D int32/int64
indices including axis 0, with full slices on the remaining axes. The RHS must
match the selection shape and dtype; destination strides must be positive and
non-overlapping, and neither the RHS nor indices may overlap destination storage.
The write produces state sharing the root allocation, preserving the actual store
in replay without rebuilding the entire cache for each layer. The Torch frontend
uses it when those conditions hold. Ordinary execution, CPU, gradient-enabled
calls, other dtypes, and other slices use ordinary indexed assignment. Index
values stay on the device.

When a capture is refused, submit only unfinished computations for its explicit
outputs and state roots. Already executed kept values form boundaries, then
complete their ordinary execution lifetime. This batch does not pull in sibling
consumers through weak synchronization or repeat completed in-place updates
after clearing their kept marks.

Pending no-grad snapshots finish before physical writes and before device recording
begins; their copies do not belong to later graph launches. Snapshot copy nodes are
also excluded from extra control inputs of pending optimizers, which could otherwise
rematerialize a returned pre-update gradient after changing its parameters.

Ordinary inference replay cannot record writes into already materialized storage. Indexed
updates of a window mask must not run only during capture while later replays
repeat its initialization and lose the mask. Such writes set a capture barrier
during warm-up, before another forward could repeat side effects. Step capture
continues to use its state-write recording mechanism.
Updates of pending temporaries without allocated storage can still form a functional kept graph.

Shape recordings of the same function on the same device share a private scratch
arena. Executor replays warm it before recording; device graphs then pin addresses
while reusing intermediate buffers and workspaces in execution order. Parameters,
persistent state, input migrations and copied return values use ordinary allocators.
The arena orders access across threads or streams and reclaims free device segments
after its final owner and executable are released; live tensors keep their storage.
Return values are copied outside the arena, so later replays cannot overwrite them.

For a small fixed set of batch shapes, keep one step callable per signature. Put backward,
optimizer updates and gradient clearing inside the callable, and keep metrics, file IO and
host-only scheduling outside it. Return any gradient snapshots needed for observation as
explicit outputs. A compiled benchmark must report its mode, warmup/capture cost and replay
counters separately from ordinary eager results.

Adam counters in the same group share replay increments while they remain private
integers. Exposure or writes materialize their values, keeping external Tensor and
NumPy aliases authoritative. Replay also checks that the group's counts agree;
unequal counts use ordinary updates rather than one shared bias-correction step.
Serialization saves actual counts, without the shared increment relationship.

Capture can use different execution policies from eager mode. Moderate FP32 Linear
products can use timed cuBLASLt GEMMs because Function construction is paid only
once. Short FP32 training attention with many heads can materialize bounded score
matrices to avoid tiled backward reconstruction; long sequences retain the
memory-efficient kernel. These choices preserve dtype, TF32 settings and dropout
semantics, but change temporary storage and initial compilation costs, so validate
numerics and memory alongside steady latency.

Training steps can also replay a closed, explicitly CPU-placed prefix of ordinary
tensor operations connected to the device graph by explicit H2D boundaries. Each
call recomputes and transfers the prefix, with that work included in step time;
input-dependent scalars and masks are not cached. Opaque code, host randomness,
and unproven device dependencies still prevent recording. Admission additionally
counts the prefix's retained-byte upper bound. After each prefix run, boundary
addresses are checked: a moved address releases the recording before the executor
takes the step, avoiding stale pointers or a duplicate optimizer update.
`_graph_has_host_prefix` and `_graph_host_prefix_bytes` identify this path; the
budget bound is not a measured memory peak.

In an inference step, the Torch frontend can specialize small, pure integer
and boolean expressions used by Python. Their tensor dependencies must be
materialized before tracing and backed by storage with tracked mutations.
Replay checks the dependency identities and versions before using the traced
values. Reads of call arguments and storage with writable external aliases
continue to require eager execution.

Step capture can also stage `where`/`nonzero` indices whose dependencies are
ordinary read-only device expressions, including storage views. Compaction and the
host read of the selected count run every step, outside device recording.
Both contents and count remain live. A preflight checks boundary shapes and
addresses before optimizer/RNG prologue hooks advance; an incompatible count
discards the retained IR before taking exactly one eager step. A replay hook
that subsequently changes the boundary raises before launching the training
graph, rather than retrying and advancing its bookkeeping twice. Opaque,
random or mutating dependencies remain ineligible. Inference replay does not
opt into this dynamic prefix contract.

The same extent guard runs during executor warmup and when device recording
is disabled or exceeds its memory budget. It pins native roots without adding
Python tensor holders. Unproven dynamic conditions switch tracing to ordinary
execution at operator construction, before an optimizer can run a kept update;
declining the trace later must not execute that update a second time.

CUDA fused Adam/AdamW read live step, learning rate, found-inf, betas, decay
and epsilon from one small device header. Scheduler changes therefore do not
force a new trace. CUDA live headers use float64 to retain Python scalar
precision before deriving FP32 update coefficients; parameter, gradient and
moment tensors retain their own dtypes. Other providers use their declared
header dtype. Providers without live-scalar support retain their guards;
coupled Adam weight decay still changes the update path and invalidates it.

DDP buffer broadcasts inside a captured training step must remain graph
dependencies. Grouped NCCL results are recorded as state writes and committed
to the original storage after the complete trace is accepted. An imperative
copy during tracing alone would omit broadcasts on later replays; retained
aliases and rank-local BatchNorm statistics must keep their usual semantics.

## Measurement protocol and historical results

The same decode step, with eager and replay measured in **separate processes**, with new inputs
each time, and every answer compared against eager:

| tf-d512-L8 decode b1s1 | Time |
| --- | --- |
| eager | 2.54–2.67 ms |
| replay | 1.57–1.79 ms |
| reference PyTorch | 1.37–1.43 ms |

About 1.5x, reproducible across runs; most of the gap is closed, but not all of it. Other
shapes are **not** listed, because they are not stable on this machine: the b8s256 forward
jumps between two states about 2x apart (14.06 ms or 6.49 ms), and the eager side does the
same, as does prefill. **Measure your own model.**

Avoid these two measurement errors:

- **Feeding the captured Var back in measures nothing.** When the input is the captured Var
  itself, replay skips the input copy, no new input is written, and the graph does not
  re-execute at all -- the call degenerates into copying the output it already holds, and the
  answer is still correct. "Replaying" this way on b8s256 gave 6.8 ms against eager's 14.0 ms.
- **Measuring both arms in one process measures ordering.** The arm that runs second starts
  from a warm state: running the exact same eager code in both arms (replay refused), the
  second measurement gave 1.57 ms and the first 2.74 ms.

**Replay is not free money.** A graph the runtime already overlaps well replays slower -- an
mlp forward is 0.33 ms eager and 0.42 ms replayed, and a convolution stack is a wash.
`measure=True` can A/B once automatically at capture time and permanently refuse if it loses,
but it is **off by default**: that measurement perturbs the very process it measures, making
every subsequent replay launch 219 kernels instead of 132 and the wrapper 30% slower -- larger
than the margin it is meant to protect.

## Where not to start

- **Do not start by "making the frontend thin".** The ceiling has been measured: the frontend
  is only 25% of graph construction, and removing all of it is not enough.
- **Do not use `Op::duplicate()` for replay.** It returns `nullptr` in the `Op` base class;
  only `BroadcastToOp` and `ReindexOp` implement it in the whole tree, so it is not a general
  primitive.
- **Do not count on reducing the node count.** Removing one broadcast node is worth 2% of the
  step.
- **Do not unfinish after the fact.** `finish_pending_liveness()` starts with
  `if (is_finished()) return;`; clearing the flag would make it **release the pending liveness
  of the same inputs a second time**, underflow the reference count, and then use-after-free.
  Keeping a graph means **not finishing on the first execution at all** (`keep_graph`), not
  undoing the finish afterwards.

## Tests

`tests/core/test_graph_replay.py`, `tests/core/test_graph_capture.py`,
`tests/core/test_graph_replay_retention.py`, `tests/core/test_step_capture.py` and
`tests/nn/test_graph_replay_multi_output.py` cover the guards, refusals and the multi-output
structure; the Torch frontend path is in
`compat/tests/torch/test_torch_compile_replay.py`.
**Every replay result must be compared against eager** -- the failure mode of replay is
"answers fast but answers with stale values", and it does not report itself.

## Why this one

Across twelve parity items against real PyTorch the pattern was **device-bound wins, host-bound
loses**: convolution 0.66/0.85 and b8s256 training 0.51 all won; decode (batch 1, seq 1) lost
at 1.97, and d1024 decode lost at 2.05. The cause of the host-bound cases was measured five
times and the conclusion did not change:

1. **Phase breakdown**: of the 2.70 ms of one decode step, Python graph construction is about
   1.6 ms, kernel launches 0.54 ms, and planning only 0.12 ms.
2. **Per-operator device time** (measured the same way on both sides: enqueue hundreds of
   repetitions of the same operator, synchronize only at the end, then divide): gemm 1.00x,
   transpose 0.99x, elementwise 1.07x -- the device side is not the problem.
3. **Node count**: removing one broadcast node is worth 2% of the whole step; node count is not
   the lever.
4. **Frontend ceiling**: strip out the whole `nn.Module` / functional layer and a block goes
   from 202.1 to 151.4 us -- the frontend is only 25% of graph construction.
5. **The floor**: even with a zero-cost frontend, decode still costs 1.21 (graph construction)
   + 1.0 (executor) = 2.2 ms, which is still 1.6x against torch's 1.37.

So everything left is the fact that **the same graph is rebuilt in Python on every step**.
`ExecPlan` has long been a value that could be kept (`src/core/exec_plan.h`: planning only reads
the graph and writes batch numbers, it neither allocates nor launches); what was missing was
**letting the graph outlive execution, accept new inputs, and refuse to replay once it no longer
holds**.
