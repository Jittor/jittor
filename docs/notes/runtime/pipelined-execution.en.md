# Lazy execution and synchronization

[Contents](../index.en.md) · [中文](pipelined-execution.md)

Graph construction, submission and completion are separate. When Python returns a tensor, it may have recorded a computation or submitted a batch of work. Devices may still be running as Python prepares the next batch.

| Goal | Approach |
| --- | --- |
| Use a result in another operation | Pass the tensor directly to the next operation. The graph tracks dependencies. |
| Read a scalar | Use `item()` on a one-element result. This waits for the data. |
| Submit pending work | `jt.sync_all(False)` submits work and runs ready callbacks. It does not establish device completion. |
| Measure time or localize errors | Wait with `jt.sync_all(True)` before and after measurement. |

The runtime can submit work early when a graph grows or a module returns. Keep the defaults in normal use. Reading each result limits overlap and fusion. Inspect the [timeline](../../performance/profiling.en.md) and [benchmark](../../performance/benchmarking.en.md) a targeted change.

Repeated inference with external calls must preserve their dependency on new inputs during replay. Extension authors should read about [graph replay](../../development/runtime/static-graph-replay.en.md).
