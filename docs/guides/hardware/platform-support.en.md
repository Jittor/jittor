# Platform and feature support

[Contents](../index.en.md) · [中文](platform-support.md)

Match your operating system, device and task. **Full** covers the stated workflow in the listed configuration. **Partial** indicates a feature subset or incomplete testing. **Unsupported** means the implementation lacks that feature.

## Choose a device

| Device and environment | Support | Scope and limits |
| --- | --- | --- |
| [CPU](../../getting-started/installation.en.md) · Linux x86-64 · Python 3.11 | Full | FP32 tensors, autograd, common layers and single-host training. Requires C++ and OpenMP. |
| [NVIDIA CUDA](../../getting-started/installation.en.md) · GeForce RTX 4090 · Linux x86-64 · CUDA 12.2 | Full | Common tensor operations and single-GPU FP32 training. Multi-GPU training needs NCCL. Low precision depends on the GPU. |
| Other unverified NVIDIA GPUs, CUDA 13 or Linux ARM64 | Partial | Check the driver and toolchain on the target GPU, then verify the operators and extensions your application needs. |
| [Ascend 910B](ascend-910b.en.md) · CANN 9 | Partial | Single-device ACL operators and selected training paths. Check HCCL, other chips and dtypes separately. |
| [Ascend 310P](ascend-310p.en.md) / 950PR | Partial | Check inference kernels and precision per model. Pay particular attention to rounding on 310P. |
| [AMD ROCm](rocm.en.md) | Partial | Native HIP device execution, hipBLAS, rocPRIM and hipRAND; optional MIOpen, hipFFT, rocSOLVER and RCCL when present in the ROCm/DTK SDK. |
| [Iluvatar Corex](corex.en.md) | Partial | SDK discovery. Device computation and training require separate checks. |

## Other operating systems and Python versions

The examples target Linux x86-64 and Python 3.11. The following configurations have partial support.

| Environment | Practical guidance |
| --- | --- |
| macOS Intel | Use Clang and libomp for CPU examples. |
| macOS Apple Silicon | Check the native CPU compiler and dependencies. CUDA examples do not apply. |
| Windows x86-64 | Run the CPU example in an MSVC developer environment. Adapt Linux shell commands. |
| Python 3.7–3.10 / 3.12–3.13 | The core package requires at least 3.7. Extensions and third-party libraries can require newer versions. Prefer 3.11 for new environments. |

Use the [installation examples](../../getting-started/installation.en.md) to check device and value. For an existing model, check the forward pass, gradients and one update on a representative batch.
