# NPU defect and performance record templates

[Section contents](../index.en.md) · [中文](npu-validation-templates.md)

This is a reference for recording results: complete real-device validation, then copy the defect or performance template into the issue/PR. For implementation ownership, start with [ACL backend contracts](../backends/acl-backend-contracts.en.md).

- Status: reusable templates; placeholders are not validation results
- Review date: 2026-09-10
- Corresponding baseline: `master` / `1a1f175e`
- Owner: NPU backend and Torch compatibility maintainers
- Recheck when: the standalone compatibility package entry point, the NPU gates, the fallback
  policy or the performance protocol changes

For validating native Jittor and the standalone Torch compat layer on Huawei Ascend.
Environment setup and real ACL probing follow the [Ascend guide](../../guides/hardware/ascend-910b.en.md);
test ownership follows the [test system](test-system.en.md), and timing constraints follow the
[benchmarking guide](../../performance/benchmarking.en.md). This page only provides record formats;
it does not maintain a second task board or issue ledger.

## How to use it and evidence requirements

Copy these templates into the relevant GitHub issue/PR. Record status, date,
baseline commit, validation scope (device, software versions, what was and was not run),
maintainer role and recheck conditions. Do not create dated reports or result trees in docs.
Active defects maintain owner, evidence links, workaround and exit criteria only in the
[historical record](https://github.com/Jittor/jittor/blob/3679de22c02c83b982432a0e1bdb3da148411c50/agent/manuals/known-issues.md);
task status is recorded in GitHub issues and PRs, and PR descriptions carry the validation
evidence. After a fix, keep the before/after evidence in the report and remove the resolved
entry according to the ledger rules.

Raw stdout/stderr, pytest XML, device snapshots, profiles, timing JSON/CSV, caches and
binaries go under `$JITTOR_LAB_ROOT/_state/ascend-validation/<run-id>/`, marked
**unversioned**. Reports keep only brief conclusions, runnable commands, relative artifact
paths and necessary checksums; do not write personal home directories, machine addresses or
fixed device numbers. External artifacts that are lost must be regenerable from the record.

Native, standalone compat and the real PyTorch oracle each use a separate process. Native mode
clears the shim activation variables; compat explicitly activates the standalone namespace and
records `torch is not jittor`. Record the source, version and installation method of both the
core package and the standalone `jittor-compat` package, and do not treat
`import jittor as torch` as compat. A real PyTorch/`torch_npu` oracle must be shown to come from
a binary implementation and must not resolve to the Jittor shim. Each process uses its own
`JITTOR_HOME` or `cache_name`; test caches must not be shared with benchmarks; the first JIT or
extension compile completes serially. Use the environment managed by the runner and do not
modify the user's `HOME`.

Set `backend_fallback=error` before starting every NPU validation process, and record
`has_acl`, `use_acl`, `use_cuda`, device residency and the values of
`jt.core.backend_fallback_count()` before and after. Computation and synchronization must
complete inside a `forbid_backend_fallbacks()` scope; merely creating lazy tensors, a successful
import, device-memory usage or the absence of fallback log lines are all insufficient proof of
NPU execution. Report unverified, environment-blocked, failed, skipped, xfailed and passed
separately; an all-skip run cannot be recorded as a pass.

## Template one: NPU defect record

The `<...>` fields below are filled in by the actual run; do not reuse pass counts or device
information from an older report.

```text
Title: <BUG-ID> <triggering operation and the error observed>
Status: <reproduced / fix pending verification / fixed / environment-blocked>
Severity / owner: <...>
Recorded at (with time zone) / what triggers a re-check: <...>
Links: <issue-ledger entry, GitHub issue/PR, existing reports>

Baseline and environment
  Core branch / full commit SHA / dirty diff or patch SHA256: <...>
  Independent compat package version / commit / install source: <...>
  Fix commit, or SHA256 of the patch not yet committed: <...>
  OS / architecture / Python executable identity and version / NumPy / pytest: <...>
  NPU model / driver / firmware / CANN / ccec / host compiler: <...>
  Visible device mapping and how it was allocated: <keep the mapping evidence in an external snapshot; do not hard-code device numbers>
  Device occupancy / health / concurrent load: <...>
  Mode and package identity: <native / independent compat; the actual import source and the identity assertion>
  State directory / JITTOR_HOME / cache_name / mode and backend environment variables: <...>

Minimal reproduction
  Input: <shape, dtype, stride, seed, the specific boundary values, and weight checksums where needed>
  Steps: <the full launch command, environment prerequisites, a versioned test node id or minimal code>
  Expected: <an independent NumPy/analytic/binary-PyTorch reference, and the basis for the tolerance>
  Actual: <the wrong values, max absolute/relative error, exception or exit code; the last line alone is not enough>
  Frequency: <failures / reruns; cold or warm cache>
  Evidence of real NPU execution: <has_acl/flags, residency assertions, where the sync happens, fallback counters before/after>
  Raw artifacts: <unversioned relative paths, SHA256 of logs/inputs/device snapshots>

Attribution and fix
  Layer: <native operator / ACL backend / compat semantics / test or environment>
  Root cause: <the causal chain the evidence supports; mark anything unconfirmed as such>
  Change: <source paths and the behavioural change; why this is the right layer to fix it>
  Workaround: <where it applies; a silent CPU fallback is never a pass>
  Boundaries not covered / risks: <...>

Before, after and regression (fill in separately for each affected mode)
  native NPU: <failure evidence before -> passing after; commands and test counts>
  independent compat NPU: <failure evidence before -> passing after; commands and test counts>
  Shared CPU semantics / related accelerator backends: <commands and results, or an explicit reason they were not verified>
  Tests added or changed: <node ids; they must assert independent values/gradients, device execution, and the fallback delta>
  skip / xfail / nodes not run: <counts, the specific reason for each, and links to existing issues>
  Acceptance criteria: <reproduced before, regression-tested after, zero fallbacks, exit code, and any required performance check>
  Conclusion: <claim only the dtypes, shapes, modes and backends this record actually verified>
```

Where differentiable computation is involved, check the forward pass, the input gradients and
all affected parameter gradients separately; CPU numerical gradients cannot substitute for NPU
backward-execution evidence. For diagnosis, `sync_run=1` can be used to localize the problem;
re-verify on the normal asynchronous path afterwards. Do not eliminate a regression by
loosening tolerances, widening skips or catching backend exceptions.

## Template two: NPU performance report

```text
Title: NPU performance of <operation/model> in native Jittor versus the independent Torch compat
Status / owner / date (with time zone) / what triggers a re-check: <...>
Goal: <latency / throughput / peak memory; declare the thresholds and the basis of comparison up front>
Environment and baseline: <as in the defect template; record SHA/dirty patch and package identity separately for each runtime>
Comparison groups: <native Jittor / independent compat / optionally genuine PyTorch + torch_npu>
Correctness precondition: <output and gradient error on identical inputs/weights, the tolerance, and evidence of NPU execution with zero fallbacks>

Workload
  Operator or model / batch / shape / dtype / layout / seed: <...>
  inference or training / grad / AMP / optimizer / compilation and fusion options: <...>
  Source of inputs and weights / checksums / how state is reset: <...>
  How inputs are kept resident on the device and how outputs are retained: <...>

Timing protocol
  Command and script version: <the runnable command, its arguments, and the versioned script path>
  A separate state directory and cache per group: <test, native, compat and oracle kept apart>
  Definition of a cold start: <new process / empty compilation cache / existing system cache -- state which costs are counted>
  Hot path: <serialized first compilation, warmup count, iterations per round, and independent repeated rounds>
  Synchronization: <sync before and after timing, including materializing every output and gradient>
  Timing window: <whether it includes graph construction, forward, backward, update, H2D/D2H, compilation and data loading>
  Clock / unit: <for example perf_counter, ms/step>
  Measurement order: <interleave the runtimes in order on the same device; record device load, temperature and host thread configuration>
  Memory basis: <allocated / reserved / total device occupancy; how the peak was sampled and over what window>
  Criteria for discarding a sample: <agreed up front; record interference or failures separately -- do not simply drop the slow ones>
  Per-operator diagnostic sync state: <a performance run must not enable sync_run=1 or any other diagnostic switch>

Raw artifacts (unversioned)
  Relative root directory: <...>
  Per-round raw latencies / environment snapshot / profile / correctness / stdout / stderr: <paths and SHA256>
```

Fill in the summary table from the actual repeated samples; leave untested cells as "not
measured" rather than `0`. p95 needs enough samples, otherwise report the sample count and the
range. Cold starts belong in their own row, not mixed into hot-path statistics.

| case / mode | baseline or patch | samples | hot-path median ms | p95 ms | throughput and unit | peak memory and measure | fallback delta | correctness |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `<case> / native` | `<SHA>` | `<n>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |
| `<case> / independent compat` | `<SHA>` | `<n>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |
| `<case> / real torch_npu (optional)` | `<version>` | `<n>` | `<...>` | `<...>` | `<...>` | `<...>` | `n/a` | `<...>` |

The conclusion states the comparison formula, for example `compat median / native median`
(below 1 means compat is faster), together with run-to-run variation, the acceptance threshold,
bottleneck evidence and the applicable scope. Before and after a fix, the workload, hardware
and protocol must be identical; results from a dirty tree are temporary evidence and must not
masquerade as a publishable performance baseline for a clean commit. When correctness fails,
a fallback occurred, the environment was disturbed or the oracle is missing, state explicitly
that the performance conclusion is not acceptable; do not let timing numbers paper over the
failure state.
