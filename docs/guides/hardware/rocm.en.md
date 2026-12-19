# AMD ROCm

[Contents](../index.en.md) · [中文](rocm.md)

Partial support. ROCm uses HIP to compile kernels for AMD GPUs. Install the ROCm SDK for your GPU and check that the current user can access it. Programs requiring MIOpen convolution or RCCL collectives cannot use those integrations here.

## Check the compiler and libraries

1. The default SDK root is `/opt/rocm`. For a custom install, set `ROCM_HOME`. Existing `ROCM_PATH` and `HIP_PATH` values are also recognized, in that order.
2. Check `bin/hipcc`, headers and shared libraries under the SDK. For `hipcc is unavailable`, inspect the path and executable permissions first.
3. Check a small tensor’s device and value before testing model gradients. Extensions using NVIDIA-specific libraries require porting.

Before import, select `JT_BACKEND=rocm` when several backends coexist. Check `jt.compiler.has_rocm` and ensure `jt.get_device_count()` is positive. Enable the device with `jt.flags.use_rocm = 1` before creating tensors. Call `y.sync()` on the output tensor. Before reading its value with `item()` or `numpy()`, check `y.location() == "device"` to confirm that the output is in device memory.
