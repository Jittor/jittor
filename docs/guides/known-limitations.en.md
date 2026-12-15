# Known Limitations

[Section contents](index.en.md) · [中文](known-limitations.md)

This page summarizes user-visible limitations from the [historical records](https://github.com/Jittor/jittor/blob/3679de22c02c83b982432a0e1bdb3da148411c50/agent/manuals/known-issues.md): numerical behavior, performance and unavailable APIs. The KI identifiers preserve their original reproduction and evidence links. This cleanup does not revalidate or close them; check the latest GitHub issue/PR and reproduce against your version before relying on an old status.

Update this summary when a limitation is fixed, with a link to its verification. Test-infrastructure-only issues remain outside this user guide.

## Numerics and semantics

| ID | Symptom | Impact |
| --- | --- | --- |
| `KI-DTYPE-002` | implicit construction in `jt.array` narrows 64-bit NumPy values to 32 bits | current default behavior, with an explicit escape hatch; specify the dtype explicitly when mixing float64 data |
| `KI-SEMANTICS-003` | backend verification for floating-point comparisons is incomplete | CPU/CUDA and NPU float32 verified; other NPU dtypes and ROCm unverified |
| `KI-OPS-002` | backend verification for integer floor-division is incomplete | CPU/CUDA/NPU verified, ROCm pending |
| `KI-COMPLEX-001` | Gaps in complex operators and higher derivatives | complex64/complex128 are native dtypes; see [complex dtypes](../notes/numerics/complex-dtype.en.md) for FFT, backend and derivative-order limits |

## Performance and memory

| ID | Symptom | Impact |
| --- | --- | --- |
| `KI-CODEGEN-001` | broadcasting against real inputs is a strided view, and fused elementwise kernels pay a division and modulo per element for it | memory-bound broadcast addition is about 4.22x the dense form |
| `KI-CODEGEN-003` | CUDA code-generated reductions lag PyTorch on UNet shapes | diffusers UNet2D training step |
| `KI-CODEGEN-004` | fused elementwise kernels in one UNet2D step are about 10% slower | same as above |
| `KI-TUNER-001` | with hand-written meta-operator product forms, matmul/conv relay does not trigger and falls back to a generic kernel | the common user path is fixed; hand-written forms are still much slower |
| `KI-OPS-006` | NaN-correct CPU max/min reductions run at only half speed | results correct, throughput halved (already improved by half) |
| `KI-EXEC-004` | pipelined execution costs 43% more peak memory | measured and accepted trade-off; see [pipelined execution](../notes/runtime/pipelined-execution.en.md) |
| `KI-EXEC-010` | backward graph construction does not participate in pipeline submission | the device is idle while the backward graph is built |
| `KI-DIST-001` | FSDP2 flat sharding peaks higher than the unsharded model | numerically correct; no memory savings, see `compat/tests/fsdp2/test_fsdp_memory.py` |
| `KI-BACKEND-011` | the oneDNN CPU path only handles float32, and per-call overhead is unmeasured | non-float32 CPU convolution/matmul goes through the generic kernel |
| — | First-run cold compilation takes significantly longer than steady-state cached runs | Reserve several minutes for the core build, up to 10–20 minutes on a cold cache for large diffusion/vision models, and 2 GB+ disk cache; subsequent runs reuse the cache |
| — | Peak VRAM on some large models (such as `vit_huge` / `convnextv2_huge` training) under graph capture (`StepCapture` / `torch.compile`) or pipelining can reach 2.8–5.3x PyTorch | Profile with `jt.profile()` and compare `jt.flags.auto_flush_ops = 0` plus `runner.invalidate()` + `jt.gc()`; see [memory optimization](../performance/memory-optimization.en.md) |

## Torch compatibility gaps

| ID | Symptom | Impact |
| --- | --- | --- |
| `KI-COMPAT-001` | the Torch namespace mixes native-only helpers with imported symbols | `dir(torch)` has more entries than real torch; registered in the Torch API inventory |
| `KI-COMPAT-002` | No general native `torch.ops.aten` surface | Adapters register bounded operators; import success does not imply arbitrary aten support |
| `KI-COMPAT-003` | nested tensors are not `Tensor` | `isinstance(torch.nested.as_nested_tensor(...), torch.Tensor)` is false |
| `KI-COMPAT-004` | Tensor aliases lack some mutation guards and dynamic trainability semantics | View autograd still differs; the former factory-leaf issue is closed |
| — | no Lightning compatibility layer | `pytorch_lightning` / `lightning` are unsupported; the in-house `jittor.lightning` was removed in 2026-07 |
| — | compiled PyTorch extensions cannot be installed | packages compiled against the PyTorch C++ ABI such as `mmcv.ops` and `torch_npu`; an architectural boundary, see [Torch compatibility](../compatibility/torch.en.md) |

## Backends and hardware

| ID | Symptom | Impact |
| --- | --- | --- |
| `KI-BACKEND-001` | narrow-integer sum/max/min lack atomics on NPU | those combinations are skipped on NPU |
| `KI-BACKEND-002` | the composite `atan2` may crash on NPU | skipped on NPU |
| `KI-BACKEND-003` | complex `irfft` may hang on NPU | skipped on NPU |
| `KI-BACKEND-006` | `cublas_test` / `cudnn_test` are dispatched to the host, which has no kernel | the two library self-check operators cannot run; the libraries themselves work |
| `KI-BACKEND-012` | the ACL descriptor cache is not wired into any runner, and the launcher and attribute migration have not run on Ascend devices | these ACL paths have only host-side evidence |
| `KI-BACKEND-013` | 7 backend gradients have no gradient tests, 1 is unimplemented | HCCL / ROCm / ACL |
| `KI-BACKEND-016` | `sd15_unet_train` occasionally crashes at 507035 on ACL (nondeterministic) | this training workload sometimes passes and sometimes fails on Ascend; `jt.flags.auto_graph_replay=0` works around it |
| `KI-BACKEND-017` | device-bound single-core-dense workloads are slower than torch_npu on Ascend | training/launch-bound graphs (`qwen3_train` about 11-13% faster) match or beat it, while `qwen3_prefill`/`vit` are slower |
| `KI-COMPILER-001` | the parallel compiler may corrupt process state | the file-level compile-pool deadlock was fixed on 2026-09-16, operator-level state remains open; see [parallel compiler segfault](../development/known-issues/parallel-compiler-segfault.en.md) |
| `KI-COMPILER-007` | CPU-only import without CUDA reports heap corruption at exit | currently reproduced only inside the gate |
| `KI-EXEC-003` | cuDNN autotuning is not isolated from the execution scheduler | training numbers silently change for the same model and input |
| `KI-EXEC-005` | a var released by another thread mid-batch makes that batch fail | rare under multiple threads and currently unverifiable |
| `KI-EXEC-008` | the CUDA convolution test file occasionally aborts when the live forward count underflows | the whole process aborts |

Backends awaiting hardware acceptance (ROCm, Iluvatar Corex, multi-card HCCL, cross-machine)
are listed in [Platform support](hardware/platform-support.en.md) and
[historical record](https://github.com/Jittor/jittor/blob/3679de22c02c83b982432a0e1bdb3da148411c50/agent/manuals/deferred-hardware.md).
