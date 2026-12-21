# AMD ROCm

[Contents](../index.en.md) · [中文](rocm.md)

Partial support. The ROCm backend compiles and executes native HIP/HIPRTC kernels for AMD GPUs and Hygon DCUs, requiring `hipcc`, the HIP runtime (`libamdhip64.so`), hipBLAS, rocPRIM, and hipRAND device headers in the SDK. When the ROCm or Hygon DTK SDK also provides the corresponding headers and shared libraries, optional MIOpen (convolution, batch norm, RNN inference), hipFFT, rocSOLVER, and RCCL integrations are enabled automatically, while native hipBLAS/HIP paths remain available when optional libraries are absent.

## Check the compiler and libraries

1. The default SDK root is `/opt/rocm`. For a custom install, set `ROCM_HOME` (on Hygon DTK, point `ROCM_HOME` to the SDK root rather than its `hip/` subdirectory). Existing `ROCM_PATH` and `HIP_PATH` values are also recognized, in that order.
2. Check `bin/hipcc`, headers and shared libraries under the SDK. For `hipcc is unavailable`, inspect the path and executable permissions first.
3. Check a small tensor’s device and value before testing model gradients. Extensions using NVIDIA-specific libraries require porting.

Before import, select `JT_BACKEND=rocm` when several backends coexist. Check `jt.compiler.has_rocm` and ensure `jt.get_device_count()` is positive. Enable the device with `jt.flags.use_cuda = 1` (the general accelerator switch) before creating tensors. Call `y.sync()` on the output tensor. Before reading its value with `item()` or `numpy()`, check `y.location() == "device"` to confirm that the output is in device memory.
