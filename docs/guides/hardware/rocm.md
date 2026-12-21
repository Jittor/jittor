# AMD ROCm

[返回目录](../index.md) · [English](rocm.en.md)

部分支持。ROCm 后端通过 HIP / HIPRTC 编译与执行面向 AMD 及海光 DCU 的原生内核，并要求 SDK 提供 `hipcc`、HIP 运行时（`libamdhip64.so`）、hipBLAS、rocPRIM 以及 hipRAND 设备头文件。当 ROCm 或海光 DTK SDK 同时提供对应头文件与共享库时，还支持可选的 MIOpen（卷积、BatchNorm、RNN 推理）、hipFFT、rocSOLVER 与 RCCL 集成；未安装可选库时原生 hipBLAS / HIP 路径仍可使用。

## 检查编译器和库

1. 默认 SDK 目录为 `/opt/rocm`。自定义安装只需设置 `ROCM_HOME`（海光 DTK 需指向 SDK 根目录而非其中的 `hip/` 子目录）。已有的 `ROCM_PATH` 或 `HIP_PATH` 也可以使用，优先级依次降低。
2. 检查 SDK 下的 `bin/hipcc`、头文件和共享库。遇到 `hipcc is unavailable` 时先检查文件位置与执行权限。
3. 先用小张量检查输出位置和数值，再测试模型所需的反向传播。依赖 NVIDIA 专用库的扩展需要移植。

多种后端共存时，在导入前设置 `JT_BACKEND=rocm`。确认 `jt.compiler.has_rocm` 为真，且 `jt.get_device_count()` 大于零。创建张量前用 `jt.flags.use_cuda = 1`（通用加速器开关）启用设备。对输出张量 `y` 调用 `y.sync()`，在用 `item()` 或 `numpy()` 读取数值前检查 `y.location() == "device"`，确认输出已存入设备内存。
